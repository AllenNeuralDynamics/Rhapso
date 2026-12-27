"""Standalone interest point matching for the terminal catalog."""
from Rhapso.cli import ui as _ui
import math
PARAMETER_KEYS = ('match_type', 'num_neighbors', 'redundancy', 'significance', 'search_radius', 'num_required_neighbors', 'ransac_sample_size', 'model_min_inliers', 'inlier_threshold', 'min_inlier_ratio', 'num_iterations', 'regularization_weight')
INTEGER_KEYS = {'num_neighbors', 'redundancy', 'num_required_neighbors', 'ransac_sample_size', 'model_min_inliers', 'num_iterations'}
REMOTE_SCRIPT = "import inspect\nimport json\nimport sys\nimport xml.etree.ElementTree as ET\nimport fsspec\nimport yaml\nimport ray\nfrom Rhapso.pipelines.ray.interest_point_matching import InterestPointMatching\nwith open(sys.argv[1], encoding='utf-8') as handle:\n    parameters = yaml.safe_load(handle)\nwith fsspec.open(parameters['n5_output_path'].rstrip('/') + '/manifest.json', 'r', skip_instance_cache=True) as handle:\n    manifest = json.load(handle)\nif not isinstance(manifest, dict) or not isinstance(manifest.get('points'), dict) or (not manifest['points']):\n    raise ValueError('The points directory has no detected-point manifest entries.')\nwith fsspec.open(parameters['xml_input_path'], 'rb', skip_instance_cache=True) as handle:\n    ET.parse(handle)\nsignature = inspect.signature(InterestPointMatching)\nparameters.pop('image_file_prefix', None)\nif 'image_file_prefix' in signature.parameters:\n    parameters['image_file_prefix'] = ''\nsignature.bind(**parameters)\nray.init(address='auto')\ntry:\n    InterestPointMatching(**parameters).run()\nfinally:\n    ray.shutdown()\n"

def choose(ask, prompt, options):
    while True:
        _ui.options(prompt, options)
        value = ask(prompt)
        if value in options:
            return value
        print('Choose one of the displayed options.')

def edit_inputs(config, ask, ask_location):
    _ui.section('SETUP / INPUT & OUTPUT')
    from Rhapso.cli import normalize_location
    for key, label in (('xml_input_path', 'XML containing detected points'), ('n5_output_path', 'Existing detected-points directory (also receives matches)')):
        while True:
            value = normalize_location(ask(label, config.get(key)))
            if config['execution_backend'] == 'aws_cpu' and (not value.startswith('s3://')):
                print('AWS matching currently requires S3 locations.')
                continue
            config[key] = value.rstrip('/') + '/' if key != 'xml_input_path' else value
            break

def validate(config):
    for key in INTEGER_KEYS:
        minimum = 0 if key == 'redundancy' else 1
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}.')
    for key in ('significance', 'search_radius', 'inlier_threshold', 'min_inlier_ratio', 'regularization_weight'):
        value = config[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number.')
    if config['significance'] < 0 or config['search_radius'] <= 0 or config['inlier_threshold'] <= 0:
        raise ValueError('Use nonnegative significance and positive search/inlier distances.')
    for key in ('min_inlier_ratio', 'regularization_weight'):
        if not 0 <= config[key] <= 1:
            raise ValueError(f'{key} must be between 0 and 1.')
    if config['model_min_inliers'] < config['ransac_sample_size']:
        raise ValueError('model_min_inliers must be at least ransac_sample_size.')
    if not isinstance(config['match_type'], str) or not config['match_type'].strip():
        raise ValueError('match_type cannot be empty.')

def edit_parameters(config, ask, ask_first=True):
    _ui.section('SETUP / PARAMETERS')
    if ask_first:
        while True:
            answer = ask('Update default matching parameters for this run? y/N', 'n').lower()
            if answer in {'n', 'no'}:
                return
            if answer in {'y', 'yes'}:
                break
            print('Please enter y or n.')
    while True:
        print()
        _ui.heading('MATCHING PARAMETERS')
        for number, key in enumerate(PARAMETER_KEYS, 1):
            print(f'  {number:>2}. {key:<26} {config[key]}')
        print('   c. Continue to run summary')
        choice = ask('Choose a parameter number, or c', 'c')
        if choice.lower() == 'c':
            try:
                validate(config)
                return
            except ValueError as error:
                print(error)
                continue
        try:
            number = int(choice)
            if not 1 <= number <= len(PARAMETER_KEYS):
                raise ValueError
        except ValueError:
            print('Choose a displayed number, or c.')
            continue
        key = PARAMETER_KEYS[number - 1]
        raw = ask(f'New value for {key}', config[key])
        try:
            if key == 'match_type':
                value = raw
            elif key in INTEGER_KEYS:
                value = int(raw)
            else:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError
            config[key] = value
        except ValueError:
            print('Enter a valid model name, whole number, or decimal.')

def arguments(config):
    keys = PARAMETER_KEYS + ('xml_input_path', 'n5_output_path', 'input_type')
    return {key: config[key] for key in keys}

def preflight(config):
    import json
    import xml.etree.ElementTree as ET
    import fsspec
    manifest_path = config['n5_output_path'].rstrip('/') + '/manifest.json'
    with fsspec.open(manifest_path, 'r', skip_instance_cache=True) as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('points'), dict) or (not manifest['points']):
        raise ValueError('Choose the existing detection output directory containing manifest.json and points.')
    with fsspec.open(config['xml_input_path'], 'rb', skip_instance_cache=True) as handle:
        ET.parse(handle)

def run_local(config):
    import inspect
    import ray
    from Rhapso.pipelines.ray.interest_point_matching import InterestPointMatching
    parameters = arguments(config)
    signature = inspect.signature(InterestPointMatching)
    parameters.pop('image_file_prefix', None)
    if 'image_file_prefix' in signature.parameters:
        parameters['image_file_prefix'] = ''
    signature.bind(**parameters)
    owns_ray = not ray.is_initialized()
    try:
        if owns_ray:
            ray.init(address='local')
        InterestPointMatching(**parameters).run()
    finally:
        if owns_ray and ray.is_initialized():
            ray.shutdown()

def review(config, ask, ask_location):
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    while True:
        _ui.summary(config, 'Interest point matching')
        print(f"Matches will be written to: {config['n5_output_path'].rstrip('/')}/matches/")
        print('Existing correspondence files for these views/labels will be replaced.')
        prompt = 'Run matching? y = run, n = edit'
        if config['execution_backend'] == 'aws_cpu':
            prompt = 'Run matching on AWS and shut this cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            choices = {'1': 'Matching parameters', '2': 'Input locations', 'c': 'Return to summary'}
            if config['execution_backend'] == 'aws_cpu':
                choices['3'] = 'AWS cluster settings'
            section = choose(ask, 'Choose a section', choices)
            if section == '1':
                edit_parameters(config, ask, ask_first=False)
            elif section == '2':
                edit_inputs(config, ask, ask_location)
            elif section == '3':
                from Rhapso.cli.cluster import edit_cluster_settings
                edit_cluster_settings(config, ask)
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y, n, or q.')
            continue
        ensure_aws_authenticated(config, ask)
        try:
            _ui.running('Interest point matching')
            validate(config)
            preflight(config)
            if config['execution_backend'] == 'local':
                run_local(config)
            else:
                from Rhapso.cli.aws import run_aws_pipeline
                effective = dict(config)
                effective['_aws_job'] = {'parameters': arguments(config), 'script': REMOTE_SCRIPT, 'locations': [config[key] for key in ('xml_input_path', 'n5_output_path')]}
                run_aws_pipeline(effective)
            _ui.complete('Interest point matching')
            return
        except Exception as error:
            cause = error
            seen = set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if is_aws_auth_error(cause):
                    print('AWS credentials were rejected. Settings are kept.')
                    ensure_aws_authenticated(config, ask, show_help=True)
                    break
                cause = cause.__cause__ or cause.__context__
            else:
                print(f'Matching did not complete: {type(error).__name__}: {error}')
            print('Settings retained. Review and confirm again to retry.')

def configure_matching():
    import yaml
    from Rhapso.cli import ask, ask_location, TEMPLATE_PATH
    defaults = yaml.safe_load(TEMPLATE_PATH.read_text())
    format_choice = choose(ask, 'Choose image format', {'1': 'Zarr', '2': 'TIFF'})
    backend_choice = choose(ask, 'Run matching on', {'1': 'Local machine', '2': 'AWS CPU cluster'})
    config = {'pipeline': 'Interest point matching', 'execution_backend': 'local' if backend_choice == '1' else 'aws_cpu'}
    if backend_choice == '2':
        from Rhapso.cli.aws import collect_cluster_settings
        config.update(collect_cluster_settings(ask))
    prefixes = {'1': ('First pass', 'rigid'), '2': ('Affine refinement', 'affine'), '3': ('Split affine', 'split_affine')}
    options = {key: f"{label} (model: {defaults.get('match_type_' + prefix, 'missing')})" for key, (label, prefix) in prefixes.items()}
    preset = choose(ask, 'Choose matching defaults', options)
    label, prefix = prefixes[preset]
    config.update(defaults_preset=label, input_type='zarr' if format_choice == '1' else 'tiff')
    for key in PARAMETER_KEYS:
        source = f'regularization_weight_matching_{prefix}' if key == 'regularization_weight' else f'{key}_{prefix}'
        if defaults.get(source) is None:
            raise ValueError(f'Matching default missing: {source}')
        config[key] = defaults[source]
    edit_inputs(config, ask, ask_location)
    edit_parameters(config, ask)
    review(config, ask, ask_location)
