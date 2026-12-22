"""Stationary follower bus stress test. Reads only; never commands motion or torque."""
import argparse
import json
from pathlib import Path
import time

from control.robot.follower import Follower
from control.robot.profile import load_profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=90)
    parser.add_argument('--hz',type=float,default=60)
    args=parser.parse_args()
    if not 0<args.seconds<=600 or not 0<args.hz<=100:
        parser.error('Use positive duration<=600s and rate<=100Hz')
    if args.output.exists(): parser.error('Choose a new output path')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(action='Read only; no target/configuration/torque writes',requested_seconds=args.seconds,
                requested_hz=args.hz,reads=0,failures=[],latency_ms=[],motion_tested=False)
    try:
        with Follower(load_profile(args.profile)) as follower:
            bus=follower.robot.bus
            result['calibration_matches']=follower.calibration_matches
            for register in ['Present_Voltage','Present_Temperature','Torque_Enable']:
                result[register]=bus.sync_read(register,normalize=False)
            start=time.monotonic();deadline=start+args.seconds;next_report=start+15
            while time.monotonic()<deadline:
                tick=time.monotonic()
                try:
                    bus.sync_read('Present_Position',normalize=False,num_retry=2)
                    result['reads']+=1
                except (ConnectionError,OSError) as exc:
                    result['failures'].append(dict(elapsed_s=time.monotonic()-start,error=str(exc)))
                    break  # No reconnect, torque change or blind retry after a persistent fault.
                result['latency_ms'].append((time.monotonic()-tick)*1000)
                if time.monotonic()>=next_report:
                    print(f"Read-only test: {result['reads']} reads; {len(result['failures'])} persistent failures",flush=True)
                    next_report+=15
                time.sleep(max(0,1/args.hz-(time.monotonic()-tick)))
            result['elapsed_s']=time.monotonic()-start
    except (ConnectionError,OSError,ValueError,RuntimeError) as exc:
        result['failures'].append(dict(error=str(exc)))
    times=result.pop('latency_ms')
    if times: result.update(mean_read_ms=sum(times)/len(times),max_read_ms=max(times))
    result['passed_stationary_test']=not result['failures'] and result.get('elapsed_s',0)>=args.seconds
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if not result['passed_stationary_test']: raise SystemExit(2)


if __name__=='__main__': main()
