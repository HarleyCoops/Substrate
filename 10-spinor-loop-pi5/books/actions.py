"""Execute only registered, read-only actions. No generated repair advice."""
import re

import guide

TOOLS = {'guide_lookup': guide.lookup}
HELP = ('I can explain common HVAC terms or find a passage in a 1959 manual. '
        'Try “What does TXV mean?” or “My compressor is knocking.”')
SOURCE = 'The source is Utilities Man 1 & C, NAVPERS 10657-B (1959), chapters 4 and 5.'
LIMIT = 'I can locate historical references. I cannot diagnose or repair equipment.'
MORE = 'Which symptom or guide term do you mean? Try “compressor knocking” or “dew point”.'
TYPE = 'Is the condenser air-cooled or water-cooled? The manual has separate entries.'
DEFINITIONS = {
    'txv': 'TXV stands for thermostatic expansion valve.',
    'hvac': 'HVAC stands for heating, ventilation and air conditioning.',
    'dew point': 'Dew point is the temperature at which cooling air reaches saturation.',
    'superheat': 'Superheat is the difference between the vapor temperature and its saturation temperature at the same pressure.',
    'saturation': 'Air reaches saturation when its relative humidity reaches 100%.',
}


def direct(text):
    q = guide.normalize(text)
    if re.fullmatch(r'(hello|hi|hey)( there)?|help|what (can you do|is this|can i ask|do you cover|topics do you cover)|how (do i use this|can you help me)', q):
        return HELP
    if re.fullmatch(r'what is your source|(what|which) (book|guide|manual) (is this|do you use|are you using)|how old is this manual|when was (this|the) (book|manual) published|what year is the guide from', q):
        return SOURCE
    if re.fullmatch(r'are you a technician|can you (do repairs|(fix|repair|diagnose) my (ac|unit))', q):
        return LIMIT
    for term, answer in DEFINITIONS.items():
        if q in (f'{term} meaning', f'{term} definition') or re.fullmatch(
            rf'((what is|define) (the |a |air )?{term}|what does (the )?{term} (stand for|mean))', q):
            return answer


def respond(question, proposal):
    result = dict(proposed_action=proposal, tool_calls=[], matches=[], notice=guide.NOTICE)
    def finish(action, reason, answer, **extra):
        return dict(result, action=action, reason=reason, answer=answer, **extra)

    high, water, air = guide.condenser(question)
    if high and ' low pressure ' in ' '+guide.normalize(question)+' ':
        return finish('CLARIFY', 'unsupported_cutout', 'The index only covers cycling on the high-pressure cutout. Is there another symptom?')
    if high and water == air:
        return finish('CLARIFY', 'missing_condenser_type', TYPE,
                      choices=['air-cooled', 'water-cooled'])
    reply = direct(question)
    if reply:
        return finish('ANSWER', 'curated_reply', reply)
    if proposal == 'CLARIFY' and not high and not guide.explicit_symptom(question):
        return finish('CLARIFY', 'model_requested_detail', MORE)
    # A proposed answer without a verified reply requires evidence.
    name = 'guide_lookup'
    evidence = TOOLS[name](question)
    matches = evidence['matches']
    result['tool_calls'].append(dict(name=name, units=[m['unit'] for m in matches]))
    if not matches or evidence['clarification']:
        return finish('CLARIFY', 'unresolved_lookup', evidence['clarification'] or MORE)
    result.update(matches=matches, source=evidence['source'], url=evidence['url'])
    reason = 'guide_match' if proposal == 'LOOKUP' else 'source_required'
    return finish('LOOKUP', reason, '\n\n'.join(m['summary'] for m in matches))
