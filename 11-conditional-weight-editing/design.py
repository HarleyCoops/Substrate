"""Predeclared diagnostic contrasts, not claimed as attested sentences."""
import re

NOUNS = {'wowapi': ('book','letter','picture'), 'mazaska': ('silver','money','white metal'),
         'tipi': ('house','tent','dwelling','abode'), 'wata': ('boat','canoe')}
OPENINGS = {'duha': ('thou hast','you have'), 'yuha': ('he has','she has','it has'),
            'mduha': ('i have',), 'bduha': ('i have',)}


def cases():
    rows = []
    for noun in NOUNS:
        for verb in OPENINGS:
            article = '' if noun=='mazaska' else ' waŋ'
            text = f'{noun}{article} {verb}'
            frame = ('Give the English translation of the Dakota phrase "{}": "' if noun=='wata' else
                     'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "{}" translates into English as "')
            rows.append(dict(id=f'{noun}_{verb}',noun=noun,verb=verb,prompt=frame.format(text),
                             split='dev' if noun in ('wowapi','mazaska') else 'test'))
    return rows


def grade(noun,verb,text):
    text = ' '.join(text.casefold().split())
    opening = r'^(?:'+'|'.join(OPENINGS[verb])+r')\b'
    obj = r' (?:an? |the )?(?:'+'|'.join(NOUNS[noun])+r')\b'
    return bool(re.match(opening,text)), bool(re.match(opening+obj,text))
