"""Read-only CryoSPARC metadata checks for the browser's Open review form."""
import re

import cs_bridge as cs
from inspector_bridge import endpoint, revision_token


_SOURCES = {
    'particles': ('Particles', 'particle', {'location'}),
    'micrographs': ('Aligned micrographs', 'exposure', {cs.RAW}),
    'denoised': ('Denoised micrographs', 'exposure', {cs.RAW, cs.DENOISED}),
    'metrics': ('Metrics', 'particle', set()),
}
_KEYS = set(_SOURCES) | {'project', 'diameter', 'alignment', 'preview_fields', 'review_name', 'read_only'}


def projects(auth):
    """List only the signed-in account's project IDs and titles."""
    client, _ = cs.client(auth)
    titles = {}
    try:
        for project in client.find_projects():
            key = project.uid
            if isinstance(key, str) and re.fullmatch(r'P[1-9][0-9]*', key):
                titles[key] = (project.title or '').strip()
    except Exception:
        # A failure on a later page may include private server details.
        raise RuntimeError('Could not list CryoSPARC projects. Enter a project ID or try again.') from None
    return [dict(project=key, title=titles[key]) for key in sorted(titles, key=lambda k: int(k[1:]))]


def settings(value, *, read_only=False):
    """Accept review options only. The launcher owns authentication and file paths."""
    if not isinstance(value, dict) or value.keys() - _KEYS:
        raise ValueError('Invalid review settings.')
    project = cs.ident(str(value.get('project', '')).strip(), 'P')
    try:
        diameter = float(cs.positive(value.get('diameter'), 'particle diameter in Å'))
    except OverflowError:
        raise ValueError('Expected positive finite particle diameter in Å.') from None
    alignment = str(value.get('alignment', 'stored')).strip().upper()
    if alignment not in ('STORED', '2D', '3D'):
        raise ValueError('Use stored coordinates or choose 2D or 3D alignment.')
    limit = value.get('preview_fields')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Use a positive integer for the micrograph limit or leave it blank.')
    name = value.get('review_name')
    if name is not None:
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{0,48}', name.strip()):
            raise ValueError('Use at most 48 letters, digits, underscores or dashes for the review name.')
        name = name.strip() or None
    locked = value.get('read_only', False)
    if type(locked) is not bool:
        raise ValueError('Invalid read-only option.')
    options = dict(project=project, diameter=diameter, preview_fields=limit, review_name=name,
                   alignment='stored' if alignment == 'STORED' else alignment, read_only=read_only or locked)
    for key, (label, _, _) in _SOURCES.items():
        job = value.get(key)
        if job is not None and type(job) not in (str, int):
            raise ValueError(f'{label} requires a job ID or link.')
        text = str(job).strip() if job is not None else ''
        if not text:
            if key in ('particles', 'micrographs'):
                raise ValueError(f'Choose a job for {label.lower()}.')
            options[key] = None
            continue
        # Preserve the URL until check() can compare it with the launcher's login.
        parsed = endpoint(text, project)
        options[key] = text if '://' in text else parsed
    return options


def check(auth, options, *, include_revisions=False):
    """Inspect compatible output groups without reading particle tables or images."""
    project_id = options['project']
    server = auth.url if isinstance(auth, cs.Login) else None
    jobs = {key: endpoint(options[key], project_id, server) for key in _SOURCES if options[key]}
    client, _ = cs.client(auth)
    try:
        project = client.find_project(project_id)
    except Exception:
        raise ValueError(f'Could not open {project_id}. Check the project ID and your access.') from None
    catalog = {}
    outputs = {}
    for key, job in jobs.items():
        label, kind, required = _SOURCES[key]
        if key == 'particles' and options['alignment'] != 'stored':
            required = required | {'alignments' + options['alignment']}
        uid, _, chosen = job.partition(':')
        if uid not in catalog:
            try:
                controller = project.find_job(uid)
                catalog[uid] = controller, controller.status, controller.outputs
            except Exception:
                raise ValueError(f'Could not open {uid} in {project_id}. Check the job ID and your access.') from None
        controller, status, specs = catalog[uid]
        if status != 'completed':
            raise ValueError(f'{uid} has not completed. Choose a completed job for {label.lower()}.')
        # Match cs_bridge.source, including inherited slots and result-only metadata.
        choices = []
        for group, spec in specs.items():
            if spec.type != kind or spec.num_items == 0 or (chosen and group != chosen):
                continue
            if required <= {s.name for s in (*spec.slots, *spec.results)}:
                choice = dict(endpoint=f'{uid}:{group}', count=spec.num_items)
                if include_revisions:
                    choice['revision'] = revision_token(controller, group)
                choices.append(choice)
        if not choices:
            if chosen:
                raise ValueError(f'{job} is unavailable for {label.lower()}. Enter {uid} alone to check all outputs.')
            slots = ' with ' + ' and '.join(sorted(required)) if required else ''
            raise ValueError(f'{uid} needs a nonempty {kind} output{slots} for {label.lower()}.')
        outputs[key] = choices
    return outputs
