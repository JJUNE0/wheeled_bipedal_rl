"""Shared SDK policy/PacketPd via a CPU worker; no hardware connections.

Isaac Sim's Python lacks ONNXRuntime. A JSON-lines worker in the installed sdk
venv keeps both engines on exactly the same policy, observations and controller.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRAINING_ROOT / "lab"))
from mj_lab.deployment_paths import sdk_root
RUNTIME = sdk_root()
CONFIG = RUNTIME/'sim2real/flamingo_light/configs/flat_s2_20k.yaml'
SDK_PYTHON = '/home/cocel/anaconda3/envs/sdk/bin/python'


class PolicyBridge:
    def __init__(self, config=CONFIG):
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH'):
            env.pop(key,None)
        self.process=subprocess.Popen([SDK_PYTHON,'-u',str(Path(__file__).resolve()),'--worker','--config',str(config)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=env)
        self.metadata=self._read()

    def _read(self):
        line=self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Policy worker stopped: {self.process.poll()}')
        result=json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def step(self, state, command):
        self.process.stdin.write(json.dumps({'state':state,'command':command})+'\n')
        self.process.stdin.flush()
        return self._read()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


def worker(config):
    sys.path.insert(0,str(RUNTIME))
    import numpy as np
    import onnxruntime as ort
    from sdk.flamingo_light.f4_light_sdk.extensions import load_config, RampedPolicy
    from sdk.flamingo_light.f4_light_sdk.extensions import policy as policy_module
    from sim2sim.flamingo_light.physics import load_physics, FlamingoActionAdapter
    class Network:
        def __init__(self,path):
            options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
            self.session=ort.InferenceSession(path,options,providers=['CPUExecutionProvider'])
            self.input=self.session.get_inputs()[0]
            assert self.input.shape[-1]==69
            assert self.session.get_outputs()[0].shape[-1]==4
        def inference(self,state):
            return self.session.run(None,{self.input.name:np.array([state],np.float32)})[0][0].tolist()
    policy_module._load_mlp_policy=Network
    cfg=load_config(config)
    policy=RampedPolicy(cfg)
    physics=load_physics('identified',cfg)
    actuator=FlamingoActionAdapter(physics)
    delay=physics['control']['delay_substeps']
    pending=deque([actuator.sh_default]*2+[0.,0.] for _ in range(delay))
    targets=[actuator.sh_default]*2+[0.,0.]
    print(json.dumps({'onnx':cfg['policy']['onnx'],'sha256':cfg['policy']['sha256'],
        'actor_dim':69,'action_dim':4,'physics_dt':0.005,'policy_hz':50,
        'profile':'identified','delay_substeps':delay,'dr':False,
        'control':'SDK RampedPolicy + sim2sim FlamingoActionAdapter.compute_packet'}),flush=True)
    tick=0
    for line in sys.stdin:
        try:
            message=json.loads(line);obs=message['state'];trace={}
            if tick%4==0:
                targets=policy.step(obs,message['command'],trace=trace)
            pending.append(np.array(targets,np.float32))
            q=np.array(obs['dof_pos']+obs['wheel_pos'],np.float32)
            qd=np.array(obs['dof_vel'],np.float32)
            torque=actuator.compute_packet(np.array(pending.popleft()),q,qd,delay)
            result={'torque':torque.tolist(),'action':policy.policy.last_action,'targets':targets}
            if trace:
                result['actor_obs']=trace['state']
            print(json.dumps(result),flush=True)
            tick+=1
        except Exception as error:
            print(json.dumps({'error':str(error)}),flush=True)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--config',type=Path,default=CONFIG)
    args=parser.parse_args()
    if args.worker:
        worker(args.config)
