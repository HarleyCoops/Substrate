"""Offline assertions or a smoke test against a deployed endpoint."""
import json
import sys
from urllib.request import Request, urlopen
from guide import lookup

cases = [
    ("What causes compressor knocking?",["fault-02"]),
    ("The compressor won't start",["fault-04"]),
    ("The compressor won't stop",["fault-01"]),
    ("My AC blows warm air",["maint-02"]),
    ("Which entry discusses the TXV?",["meter-02"]),
    ("What is dew point?",["psych-01"]),
    ("High head pressure in a water-cooled condenser",["diag-01"]),
    ("High head pressure in an air-cooled condenser",["diag-02"]),
    ("Short cycling",["diag-01","diag-02"]),
    ("Why is my refrigerator's WiFi slow?",[]),
]


def run(url=None):
    for question,expected in cases:
        if url:
            req=Request(url.rstrip('/')+'/ask',data=json.dumps(dict(question=question)).encode(),
                        headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=20) as f:
                r=json.load(f)
        else:
            r=lookup(question)
        assert [d['unit'] for d in r['matches']]==['ac59-'+n for n in expected],question
        assert bool(r['clarification'])==(len(expected)!=1),question
        assert all(d['chapter_pages'] for d in r['matches'])
    print(len(cases),'guide checks passed')


if __name__=='__main__':
    run(*sys.argv[1:])
