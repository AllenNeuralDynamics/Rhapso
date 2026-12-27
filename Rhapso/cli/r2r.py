"""R2R CLI configuration for the existing AWS entrypoint."""
from Rhapso.cli import ui as _ui
from copy import deepcopy
import inspect
import math
from pathlib import Path
TEMPLATE = Path(__file__).resolve().parent.parent / 'pipelines/ray/param/template/r2r.yml'
ROOTS = ('fixed_root', 'moving_root', 'output_dir')
DERIVED = ('r2r_registration_base', 'r2r_alignment_base', 'n5_path_split', 'pre_xml_path_rigid', 'post_xml_path_rigid', 'solver_history_path_rigid', 'pre_xml_path_affine', 'post_xml_path_affine', 'solver_history_path_affine', 'pre_xml_path_split_affine', 'post_xml_path_split_affine', 'solver_history_path_split_affine', 'split_xml_path_split_affine')

def resolve(config):
    root = config['output_dir'].rstrip('/')
    config['output_dir'] = root
    registration = root + '/registration'
    config.update(r2r_registration_base=registration, r2r_alignment_base=registration + '/interestpoints', n5_path_split=registration + '/interestpoints', split_xml_path_split_affine=registration + '/moving.split.dataset.xml')
    for stage in ('rigid', 'affine', 'split_affine'):
        name = stage.replace('_', '-')
        before = 'affine.registered.xml' if stage == 'split_affine' else 'combined.detected.xml'
        config['pre_xml_path_' + stage] = registration + '/' + before
        config['post_xml_path_' + stage] = registration + f'/{name}.registered.xml'
        config['solver_history_path_' + stage] = registration + f'/metrics/{name}.metrics.json'

def group(key):
    if key in {'block_shape_zyx', 'field_level', 'output_level', 'fixed_setup_id'}:
        return 'TPS / prewarp'
    if key.startswith('matching_qc_') or key in {'downsample_xyz', 'post_prewarp_qc_downsample_xyz'}:
        return 'QC'
    if key in {'point_density', 'min_points', 'max_points', 'error', 'exclude_radius', 'target_image_size', 'target_overlap'}:
        return 'Split dataset'
    if 'solver' in key or key.startswith(('relative_threshold', 'absolute_threshold', 'max_cleanup_rounds')) or key in {'damp', 'max_iterations', 'max_allowed_error', 'max_plateauwidth', 'min_matches'}:
        return 'Solver'
    if key.startswith(('match_type', 'num_neighbors', 'redundancy', 'significance', 'search_radius', 'num_required_neighbors', 'ransac_sample_size', 'model_min_inliers', 'inlier_threshold', 'min_inlier_ratio', 'num_iterations', 'regularization_weight_matching')):
        return 'Matching'
    return 'Detection'

def groups(config):
    result = {name: [] for name in ('Detection', 'Matching', 'Solver', 'Split dataset', 'TPS / prewarp', 'QC')}
    for key in config:
        if key not in ROOTS + DERIVED and key not in {'file_type', 'input_type'}:
            result[group(key)].append(key)
    return {name: keys for name, keys in result.items() if keys}

def validate(config):
    for key in ('raw_threshold_fixed', 'filtered_threshold_fixed', 'raw_threshold_moving', 'filtered_threshold_moving', 'sigma', 'sigma_ratio', 'background', 'min_distance', 'min_intensity', 'max_intensity', 'median_filter', 'combine_distance', 'point_density', 'error', 'exclude_radius', 'damp', 'max_allowed_error'):
        if type(config.get(key)) not in {int, float}:
            raise ValueError(f'{key} must be numeric.')
    for key, value in config.items():
        if isinstance(value, float) and (not math.isfinite(value)):
            if key != 'max_allowed_error' or value != math.inf:
                raise ValueError(f'{key} must be finite; positive .inf is allowed for max_allowed_error.')
    for key in ('dsxy', 'dsz', 'chunks_per_bound', 'num_iterations', 'max_iterations', 'max_plateauwidth', 'min_matches'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    for key in ('field_level', 'output_level', 'fixed_setup_id', 'max_spots', 'min_points', 'max_points'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer; zero limits are preserved.')
    for key in ('sigma', 'sigma_fixed', 'sigma_moving', 'sigma_ratio'):
        value = config.get(key)
        if value is not None and (type(value) not in {int, float} or value <= 0):
            raise ValueError(f'{key} must be positive, or null for an optional override.')
    if type(config['overlap_only']) is not bool:
        raise ValueError('overlap_only must be true or false.')
    if config['max_intensity'] <= config['min_intensity']:
        raise ValueError('max_intensity must exceed min_intensity.')
    for key in ('block_shape_zyx', 'target_image_size', 'target_overlap', 'downsample_xyz', 'matching_qc_metric_downsample_xyz', 'matching_qc_downsample_xyz', 'post_prewarp_qc_downsample_xyz'):
        value = config.get(key)
        if value is None:
            continue
        integer = key in {'block_shape_zyx', 'target_image_size', 'target_overlap'}
        minimum = 0 if key == 'target_overlap' else 1e-15
        if not isinstance(value, (list, tuple)) or len(value) != 3 or any((type(item) not in {int, float} or not math.isfinite(item) or item < minimum or (integer and type(item) is not int) for item in value)):
            raise ValueError(f"{key} requires three valid {('integer ' if integer else '')}values.")
    if any((overlap >= size for overlap, size in zip(config['target_overlap'], config['target_image_size']))):
        raise ValueError('Each target_overlap must be smaller than its target_image_size.')
    for key, value in config.items():
        if value is None:
            continue
        if key.startswith(('regularization_weight', 'min_inlier_ratio')) and (not 0 <= value <= 1):
            raise ValueError(f'{key} must be between 0 and 1.')
        if key.startswith(('raw_threshold_', 'filtered_threshold_')) and value < 0:
            raise ValueError(f'{key} must be nonnegative.')

def locations(config, job, ask):
    _ui.section('SETUP / INPUT & OUTPUT')
    from Rhapso.cli.alignment_stages import read_location
    for key, label in (('fixed_root', 'Fixed / reference Zarr volume'), ('moving_root', 'Moving Zarr volume'), ('output_dir', 'R2R output directory')):
        config[key] = read_location(job, ask, label, config.get(key)).rstrip('/')
        job[key] = config[key]
    resolve(config)

def edit(config, keys, title, ask):
    import yaml
    while True:
        _ui.heading('\n' + title.upper())
        for index, key in enumerate(keys, 1):
            print(f'  {index:>2}. {key:<38} {config[key]}')
        choice = ask('Choose a parameter number, or c to continue', 'c').lower()
        if choice == 'c':
            return
        try:
            index = int(choice)
            if not 1 <= index <= len(keys):
                raise ValueError('Choose a displayed number or c.')
            key = keys[index - 1]
            current = config[key]
            default = 'null' if current is None else str(current)
            raw = ask(f'New value for {key}', default)
            if raw == default:
                continue
            if key == 'max_allowed_error' and raw.lower() in {'inf', '+inf', '.inf', '+.inf'}:
                config[key] = math.inf
            elif raw.lower() in {'null', 'none', '-'}:
                config[key] = None
            elif isinstance(current, str):
                config[key] = raw
            elif isinstance(current, bool):
                values = {'true': True, 'yes': True, 'y': True, '1': True, 'false': False, 'no': False, 'n': False, '0': False}
                if raw.lower() not in values:
                    raise ValueError('Enter true or false.')
                config[key] = values[raw.lower()]
            else:
                config[key] = yaml.safe_load(raw)
        except (ValueError, TypeError, yaml.YAMLError) as error:
            print(f'Invalid value: {error}')

def configure_r2r():
    import yaml
    from Rhapso.cli import ask, Cancelled
    from Rhapso.cli.alignment_stages import choose
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    config = deepcopy(yaml.safe_load(TEMPLATE.read_text()))
    if not isinstance(config, dict):
        raise ValueError('R2R defaults must be a YAML mapping.')
    job = {'pipeline': 'R2R alignment + warping'}
    backend = '2'
    print('R2R uses your existing AWS pipeline from this terminal.')
    job['execution_backend'] = 'local' if backend == '1' else 'aws_cpu'
    if backend == '2':
        from Rhapso.cli.r2r import collect_r2r_cluster_settings as collect_cluster_settings
        job.update(collect_cluster_settings(ask))
    print(f'R2R defaults: {TEMPLATE}')
    locations(config, job, ask)
    config.update(file_type='zarr', input_type='zarr')
    _ui.section('SETUP / PARAMETERS')
    while True:
        answer = ask('Update default R2R parameters for this run? y/N', 'n').lower()
        if answer in {'y', 'yes', 'n', 'no'}:
            break
        print('Please enter y or n.')
    editing = answer in {'y', 'yes'}
    while True:
        resolve(config)
        if editing:
            sections = groups(config)
            names = list(sections)
            options = {str(index): name for index, name in enumerate(names, 1)}
            options.update(i='Input / output locations', c='Continue to run summary')
            if backend == '2':
                options['a'] = 'AWS cluster settings'
            choice = choose(ask, 'Choose a section', options)
            if choice == 'i':
                locations(config, job, ask)
            elif choice == 'a':
                from Rhapso.cli.cluster import edit_cluster_settings
                edit_cluster_settings(job, ask)
            elif choice == 'c':
                editing = False
            else:
                name = names[int(choice) - 1]
                edit(config, sections[name], name, ask)
            continue
        _ui.summary({**job, **config}, 'R2R alignment + warping')
        print(f"  Displacement field: {config['output_dir']}/registration/displacement_field.zarr")
        print(f"  Final output:       {config['output_dir']}/final/")
        print('Existing output files may be replaced; retry starts the full workflow again.')
        prompt = 'Run R2R? y = run, n = edit'
        if backend == '2':
            prompt = 'Run R2R on AWS and shut the cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            editing = True
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y, n, or q.')
            continue
        try:
            _ui.running('R2R alignment + warping')
            validate(config)
            ensure_aws_authenticated(job, ask)
            run_existing_r2r(config, job)
            _ui.complete('R2R alignment + warping')
            return
        except (Cancelled, EOFError, KeyboardInterrupt):
            raise
        except Exception as error:
            cause, seen = (error, set())
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if is_aws_auth_error(cause):
                    ensure_aws_authenticated(job, ask, show_help=True)
                    break
                cause = cause.__cause__ or cause.__context__
            else:
                print(f'R2R did not complete: {type(error).__name__}: {error}')
            print('Your settings are kept. Review and confirm again to retry.')

def collect_r2r_cluster_settings(ask):
    import hashlib
    from copy import deepcopy
    import yaml
    from Rhapso.r2r.registration_and_alignment import CLUSTER_DIR, CLUSTER_YML, REMOTE_PYTHON
    from Rhapso.cli.cluster import initialize, edit_cluster_settings
    path = (Path(CLUSTER_DIR) / CLUSTER_YML).expanduser().resolve()
    contents = path.read_bytes()
    config = {'aws_cluster_config': str(path), 'aws_remote_python': REMOTE_PYTHON, 'aws_shutdown_after_run': True}
    initialize(config, yaml.safe_load(contents))
    config['_aws_cluster_baseline'] = deepcopy(config['_aws_cluster'])
    config['_aws_cluster_source_hash'] = hashlib.sha256(contents).hexdigest()
    print(f'\nR2R cluster defaults: {path}')
    while True:
        answer = ask('Update cluster settings? y/N', 'n').lower()
        if answer in {'n', 'no'}:
            return config
        if answer in {'y', 'yes'}:
            edit_cluster_settings(config, ask)
            return config
        print('Please enter y or n.')

def run_existing_r2r(config, job):
    import os
    import shlex
    import shutil
    import subprocess
    import sys
    import tempfile
    import yaml
    source = Path(job['aws_cluster_config']).expanduser().resolve()
    cluster = job.get('_aws_cluster') or yaml.safe_load(source.read_text())
    payload = deepcopy(config)
    folder = Path(tempfile.mkdtemp(prefix='rhapso-r2r-'))
    cluster_path = None
    process = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=source.parent, prefix='.rhapso-r2r-', suffix='.yml', delete=False) as handle:
            cluster_path = Path(handle.name)
            yaml.safe_dump(cluster, handle, sort_keys=False)
        payload.update(cluster_dir=str(cluster_path.parent), cluster_yml=cluster_path.name, remote_python=job['aws_remote_python'])
        parameters = folder / 'parameters.yml'
        parameters.write_text(yaml.safe_dump(payload, sort_keys=False))
        environment = dict(os.environ)
        environment.update(RHAPSO_R2R_CLUSTER_DIR=str(cluster_path.parent), RHAPSO_R2R_CLUSTER_YML=cluster_path.name, RHAPSO_R2R_REMOTE_PYTHON=job['aws_remote_python'])
        program = "import sys\nfrom Rhapso.pipelines.ray.aws.r2r_pipeline import main\nprint('R2R completed:', main(sys.argv[1]))\n"
        command = [sys.executable, '-u', '-c', program, str(parameters)]
        print('Running existing Rhapso/pipelines/ray/aws/r2r_pipeline.py', flush=True)
        process = subprocess.Popen(command, cwd=str(Path(__file__).resolve().parent.parent.parent), env=environment)
        try:
            status = process.wait()
        except KeyboardInterrupt:
            print('Waiting for the R2R entrypoint to finish cleanup...', flush=True)
            process.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)
    finally:
        if process is None or process.poll() is not None:
            if cluster_path is not None:
                cluster_path.unlink(missing_ok=True)
            shutil.rmtree(folder)
        else:
            print(f'R2R is still exiting; retained settings: {folder}', flush=True)
            if cluster_path is not None:
                print('Cluster shutdown command: ' + shlex.join(['ray', 'down', str(cluster_path), '-y']), flush=True)
