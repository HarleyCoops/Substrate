"""Measure a running CPU service via loopback. Always test output as well as speed."""
import json
import statistics
import sys
import time
from urllib.request import Request, urlopen

url='http://127.0.0.1:8797'
def request(route, body):
    payload=Request(url+route,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.perf_counter()
    with urlopen(payload,timeout=180) as response:
        result=json.load(response)
    return result,time.perf_counter()-t


def main():
    report={'url':url,'trials':[],'guide':[]}
    for prompt in ['What is the dew point?', 'My air conditioner is blowing warm air.',
                   'Why is the compressor knocking?', 'The unit keeps cycling on and off.',
                   'How do I connect the AC to Wi-Fi?']:
        replies=[request('/ask',dict(question=prompt)) for _ in range(5)]
        response=replies[-1][0]
        report['guide'].append(dict(prompt=prompt,answer=response,median_ms=1000*statistics.median(t for _,t in replies)))
    for book,prompt in [('hvac','What is the dew point?'),('dakota','book = ')]:
        for loops in [1,3,6]:
            body=dict(book=book,text=prompt,loops=loops)
            request('/predict',body)
            scores=[request('/predict',body)[1] for _ in range(3)]
            trials=[request('/predict',dict(**body,generate=12)) for _ in range(3)]
            assert all(r['bytes']==trials[0][0]['bytes'] for r,t in trials)
            times=[round(t,5) for r,t in trials]
            row=dict(**body,completion=trials[0][0]['completion'],output_bytes=12,elapsed=times,
                     median_seconds=statistics.median(times),bytes_per_sec=12/statistics.median(times),
                     scores_only_median_ms=statistics.median(scores)*1000)
            report['trials'].append(row)
            print(row,flush=True)
            with open(sys.argv[1],'w') as f:
                json.dump(report,f,indent=2)
                f.write('\n')


if __name__=='__main__':
    main()
