"""Read-only GitHub data via the client's gh login. No shell or generic URL tool."""
import json
import os
import re
import subprocess
from datetime import datetime

REPOS = ('HarleyCoops/Math-To-Manim','HarleyCoops/Substrate')

def schema(name, description, properties):
    return dict(type='function', function=dict(name=name,description=description,
        parameters=dict(type='object',properties=properties,required=list(properties),
                        additionalProperties=False)))

REPO = {'repo':dict(type='string',enum=list(REPOS))}
TOOLS = [
    schema('multiply','Multiply two integers.',{k:dict(type='integer') for k in ('a','b')}),
    schema('github_push','Most recent visible push by my signed-in GitHub account, all refs.',REPO),
    schema('github_repo','Read repository metadata and default branch.',REPO),
    schema('github_commits','Three latest default branch commits. Commit dates are not pushes.',REPO),
]

def api(path):
    proc=subprocess.run(['gh','api','--hostname','github.com','--method','GET',path],
        stdin=subprocess.DEVNULL,capture_output=True,timeout=15,
        env=dict(os.environ,GH_PROMPT_DISABLED='1',GH_PAGER='cat'))
    if proc.returncode:
        raise OSError('GitHub unavailable')
    return json.loads(proc.stdout)

def resolve(value):
    if not isinstance(value,str) or len(value)>100:
        raise ValueError()
    for repo in REPOS:
        if value.lower()==repo.lower() or re.fullmatch(
            repo.split('/')[1].replace('-',r'[ _-]*'),value,re.I):
            return repo
    raise ValueError()

def latest(repo,base):
    actor=api('user')['login']
    for page in range(1,4):
        events=api(f'{base}/events?per_page=100&page={page}')
        if not isinstance(events,list): raise ValueError()
        matches=[e for e in events if e.get('type')=='PushEvent' and
                 e['actor']['login'].casefold()==actor.casefold() and
                 e['repo']['name'].casefold()==repo.casefold()]
        if matches:
            event=max(matches,key=lambda e:e['created_at'])
            stamp=event['created_at']
            dt=datetime.fromisoformat(stamp.replace('Z','+00:00'))
            if dt.tzinfo is None: raise ValueError()
            payload=event['payload']
            return dict(repo=repo,actor=actor,event_id=event['id'],ref=payload['ref'],
                head=payload.get('head'),push_utc=stamp,client_local=dt.astimezone().isoformat(),
                scope='Latest visible PushEvent. Events can be delayed.')
        if len(events)<100: break
    return dict(error='No matching recent PushEvent visible. Push time unknown.',actor=actor,repo=repo)

def dispatch(name,args):
    if not isinstance(args,dict): raise ValueError()
    if name=='multiply':
        if set(args)!={'a','b'} or not all(type(v) is int and abs(v)<=10**9 for v in args.values()):
            raise ValueError()
        return args['a']*args['b']
    if set(args)!={'repo'}: raise ValueError()
    repo=resolve(args['repo'])
    base='repos/'+repo
    if name=='github_push': return latest(repo,base)
    if name=='github_repo':
        r=api(base)
        return dict(repo=repo,default_branch=r['default_branch'],url=r['html_url'],private=r['private'])
    if name=='github_commits':
        return [dict(sha=c['sha'],committed_at=c['commit']['committer']['date'],
                     subject=c['commit']['message'].split('\n')[0][:120],url=c['html_url'])
                for c in api(base+'/commits?per_page=3')]
    raise ValueError()

def invoke(name,args):
    try:
        return dispatch(name,args)
    except (OSError,subprocess.TimeoutExpired):
        return dict(error='GitHub read failed. Check gh auth status, connectivity and repository access.')
    except (ValueError,TypeError,KeyError,AttributeError,IndexError):
        return dict(error='Unsupported tool, arguments or response. Use /tools to see permitted inputs.')
