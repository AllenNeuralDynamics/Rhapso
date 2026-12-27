"""Rhapso welcome screen, pipeline catalog, and detection configuration."""
from Rhapso.cli import ui as _ui

import argparse
from pathlib import Path
from urllib.parse import urlsplit


BANNER = """
████████    ██      ██    ██████    ████████      ████████    ██████
██      ██  ██      ██  ██      ██  ██      ██  ██          ██      ██
██      ██  ██      ██  ██      ██  ██      ██  ██          ██      ██
████████    ██████████  ██████████  ████████      ██████    ██      ██
██  ██      ██      ██  ██      ██  ██                  ██  ██      ██
██    ██    ██      ██  ██      ██  ██                  ██  ██      ██
██      ██  ██      ██  ██      ██  ██          ████████      ██████
"""

PIPELINES = (
    ('Interest point detection', 'Find interest points in image tiles.'),
    ('Interest point matching', 'Match existing points between tiles.'),
    ('Phase correlation', 'Estimate shifts between overlapping tiles.'),
    ('Solver', 'Optimize tile alignment from existing matches.'),
    ('Split dataset', 'Split aligned tiles and generate split interest points.'),
    ('Fusion', 'Combine aligned tiles into a volume.'),
    ('Multiscale', 'Build an image resolution pyramid.'),
    ('Interest point alignment', 'Detection, matching, and solver.'),
    ('Phase correlation alignment', 'Phase correlation and solver.'),
    ('Fusion + multiscale', 'Fuse aligned tiles and build a pyramid.'),
    ('R2R alignment + warping', 'Align imaging rounds, build a TPS displacement field, and warp the moving volume.'),
)

TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent
    / "pipelines" / "ray" / "param" / "template" / "zarr.yml"
)

DETECTION_DEFAULT_KEYS = (
    "dsxy", "dsz", "min_intensity", "max_intensity", "sigma", "threshold",
    "median_filter", "combine_distance", "chunks_per_bound", "max_spots",
    "overlap_only",
)


class Cancelled(Exception):
    """The user chose to leave the configuration flow."""


def ask(prompt, default=None):
    suffix = f' [{default}]' if default is not None else ''
    while True:
        value = input(_ui.prompt(prompt, default)).strip()
        if value.lower() in {'q', 'quit', 'exit'}:
            raise Cancelled
        if value:
            return value
        if default is not None:
            return str(default)
        print('Please enter a value.')


def normalize_location(value):
    """Normalize a local or S3 location without accessing the images."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if not value.strip():
        raise ValueError("The location cannot be empty.")
    if value.startswith("s3://"):
        parts = urlsplit(value)
        if not parts.netloc or parts.query or parts.fragment:
            raise ValueError("Use an S3 location such as s3://bucket/folder/.")
        return value.rstrip("/")
    if "://" in value:
        raise ValueError("Use a local filesystem path or an s3:// location.")
    return str(Path(value).expanduser().resolve())


def ask_location(prompt):
    while True:
        try:
            return normalize_location(ask(prompt))
        except ValueError as error:
            print(error)


def join_location(root, name):
    return root.rstrip("/") + "/" + name


def load_detection_defaults(file_type='zarr'):
    if file_type not in {'zarr', 'tiff'}:
        raise ValueError('Choose zarr or tiff.')
    template_path = TEMPLATE_PATH.with_name(file_type + '.yml')
    import yaml
    if not template_path.is_file():
        raise ValueError(f'Detection template not found: {template_path}')
    try:
        with template_path.open(encoding='utf-8') as handle:
            defaults = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f'Invalid YAML in {template_path}: {error}') from error
    if not isinstance(defaults, dict):
        raise ValueError('The detection template must contain a YAML mapping.')
    missing = [key for key in DETECTION_DEFAULT_KEYS if defaults.get(key) is None]
    if missing:
        raise ValueError('Missing detection defaults: ' + ', '.join(missing))
    if not isinstance(defaults.get('run_generate_xml', True), bool):
        raise ValueError('run_generate_xml must be a YAML boolean (true or false).')
    return defaults






def edit_detection_parameters(config, ask_first=True):
    _ui.section('SETUP / PARAMETERS')
    import math
    if ask_first:
        print()
        while True:
            answer = ask('Update default detection parameters for this run? y/N', 'n').lower()
            if answer in {'n', 'no'}:
                return
            if answer in {'y', 'yes'}:
                break
            print('Please enter y or n.')
    while True:
        print()
        _ui.heading('DETECTION PARAMETERS')
        print()
        for number, key in enumerate(DETECTION_DEFAULT_KEYS, start=1):
            print(f'  {number:>2}. {key:<24} {config[key]}')
        print()
        print('   c. Continue to run summary')
        print()
        choice = ask('Choose a parameter number, or c to continue', 'c')
        if choice.lower() == 'c':
            return
        try:
            number = int(choice)
        except ValueError:
            print('Enter a parameter number, or c to continue.')
            continue
        if not 1 <= number <= len(DETECTION_DEFAULT_KEYS):
            print(f'Enter a number between 1 and {len(DETECTION_DEFAULT_KEYS)}.')
            continue
        key = DETECTION_DEFAULT_KEYS[number - 1]
        current = config[key]
        while True:
            raw = ask(f'New value for {key}', current)
            try:
                if isinstance(current, bool):
                    choices = {'true': True, 'yes': True, 'y': True, '1': True, 'false': False, 'no': False, 'n': False, '0': False}
                    if raw.lower() not in choices:
                        raise ValueError('Enter true or false.')
                    value = choices[raw.lower()]
                elif isinstance(current, int):
                    value = int(raw)
                elif isinstance(current, float):
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError('Enter a finite number.')
                else:
                    value = raw
            except ValueError:
                print('Invalid value. Use a whole number, decimal, or true/false as appropriate.')
                continue
            config[key] = value
            break


def configure_detection():
    print()
    _ui.section('SETUP / IMAGE FORMAT')
    print('  1. Zarr')
    print('  2. TIFF')
    print()
    while True:
        choice = ask('Choose a format (1–2)')
        if choice in {'1', '2'}:
            file_type = {'1': 'zarr', '2': 'tiff'}[choice]
            break
        print('Please enter 1 for Zarr or 2 for TIFF.')
    defaults = load_detection_defaults(file_type)
    _ui.note('Defaults: ' + str(TEMPLATE_PATH.with_name(file_type + '.yml')))
    print()
    _ui.section('SETUP / EXECUTION')
    print('  1. Local machine')
    print('  2. AWS CPU cluster')
    print()
    while True:
        choice = ask('Choose where to run (1–2)')
        if choice in {'1', '2'}:
            execution_backend = {'1': 'local', '2': 'aws_cpu'}[choice]
            break
        print('Please enter 1 for local or 2 for an AWS CPU cluster.')
    print()
    cluster_settings = {}
    if execution_backend == 'aws_cpu':
        from Rhapso.cli.aws import collect_cluster_settings
        cluster_settings = collect_cluster_settings(ask)

    def data_location(prompt):
        while True:
            value = ask_location(prompt)
            if execution_backend == 'aws_cpu' and (not value.startswith('s3://')):
                print('AWS detection currently requires S3 locations.')
                continue
            return value
    _ui.section('SETUP / INPUT & OUTPUT')
    image_path = data_location('Image input directory / Zarr store')
    output_path = data_location('Output directory')
    generate_xml = defaults.get('run_generate_xml', True) and (file_type == 'zarr' or execution_backend == 'local')
    if generate_xml:
        channel = ask('Channel for XML generation', defaults.get('channel')) if file_type == 'zarr' else None
        input_xml = join_location(output_path, 'dataset.xml')
    else:
        channel = None
        input_xml = data_location('Existing input XML path')
    config = {'execution_backend': execution_backend, **cluster_settings, 'run_generate_xml': generate_xml, 'channel': str(channel) if channel is not None else None, 'run_type': defaults.get('run_type', 'ray'), 'xml_file_path_detection': input_xml, 'image_file_prefix': image_path.rstrip('/') + '/', 'xml_output_file_path': join_location(output_path, 'rhapso-detection.xml'), 'n5_output_file_prefix': output_path.rstrip('/') + '/', 'file_type': file_type, **{key: defaults[key] for key in DETECTION_DEFAULT_KEYS}}
    edit_detection_parameters(config)
    print()
    confirm_and_run_detection(config)


def main():
    parser = argparse.ArgumentParser(description='Browse the Rhapso pipeline catalog.')
    parser.parse_args()
    _ui.catalog(PIPELINES, BANNER)
    while True:
        try:
            choice = input(_ui.prompt(f'Choose a pipeline (1-{len(PIPELINES)})')).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if choice.lower() in {'q', 'quit', 'exit'}:
            return
        try:
            number = int(choice)
        except ValueError:
            print('Please enter a pipeline number, or q to quit.')
            continue
        if not 1 <= number <= len(PIPELINES):
            print(f'Please enter a number between 1 and {len(PIPELINES)}.')
            continue
        name, description = PIPELINES[number - 1]
        print()
        _ui.section(name, description)
        if number == 5:
            try:
                from Rhapso.cli.split import configure_split
                configure_split()
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure split: {error}\n')
            return
        if number > 5:
            number -= 1
        if number == 1:
            try:
                configure_detection()
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nDetection setup or execution failed: {error}\n')
        if number == 2:
            try:
                from Rhapso.cli.matching import configure_matching
                configure_matching()
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure matching: {error}\n')
        if number in {3, 4}:
            try:
                from Rhapso.cli.alignment_stages import configure_stage
                configure_stage('phase' if number == 3 else 'solver')
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure this stage: {error}\n')
        if number == 5:
            try:
                from Rhapso.cli.fusion import configure_fusion
                configure_fusion()
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure fusion: {error}\n')
        if number in {6, 7, 8, 9}:
            try:
                from Rhapso.cli.workflows import configure_workflow
                configure_workflow(number)
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure pipeline: {error}\n')
        if number == 10:
            try:
                from Rhapso.cli.r2r import configure_r2r
                configure_r2r()
            except (Cancelled, EOFError, KeyboardInterrupt):
                print()
            except (ValueError, OSError, TypeError, ImportError) as error:
                parser.exit(1, f'\nCould not configure R2R: {error}\n')
        return


def run_local_detection(config):
    from Rhapso.cli.components import detection_step, run_steps
    import inspect
    import ray
    from Rhapso.pipelines.ray.interest_point_detection import InterestPointDetection
    parameters = {key: config[key] for key in DETECTION_DEFAULT_KEYS}
    parameters.update(file_type=config['file_type'], xml_file_path=config['xml_file_path_detection'], image_file_prefix=config['image_file_prefix'], xml_output_file_path=config['xml_output_file_path'], n5_output_file_prefix=config['n5_output_file_prefix'])
    detector_signature = inspect.signature(InterestPointDetection)
    if 'run_type' in detector_signature.parameters:
        parameters['run_type'] = 'ray'
    detector_signature.bind(**parameters)
    generator = None
    if config['run_generate_xml']:
        if config['file_type'] == 'tiff':
            from Rhapso.util.generate_xml_from_tiff import GenerateXML
        else:
            from Rhapso.util.generate_xml_from_zarr import GenerateXML
        generator_parameters = {'dataset_path': config['image_file_prefix'], 'output_xml_path': config['xml_file_path_detection'], 'channel': config['channel']}
        inspect.signature(GenerateXML).bind(**generator_parameters)
        generator = GenerateXML(**generator_parameters)
    output = config['n5_output_file_prefix']
    if not output.startswith('s3://'):
        Path(output).mkdir(parents=True, exist_ok=True)
    owns_ray = not ray.is_initialized()
    try:
        if owns_ray:
            ray.init(address='local')
        if generator is not None:
            print('Generating input XML...')
            generator.run()
        run_steps([detection_step(parameters)], 'local')
    finally:
        if owns_ray and ray.is_initialized():
            ray.shutdown()


def confirm_and_run_detection(config):
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    from Rhapso.cli.aws import run_aws_detection, ClusterRunError
    while True:
        _ui.summary(config, 'Interest point detection')
        prompt = 'Run with these settings? y = run, n = edit parameters'
        if config['execution_backend'] == 'aws_cpu':
            prompt = 'Start AWS detection and shut this cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            if config['execution_backend'] == 'aws_cpu':
                from Rhapso.cli.cluster import edit_cluster_settings
                while True:
                    _ui.section('EDIT SETTINGS')
                    print('  1. Detection parameters')
                    print('  2. AWS cluster settings')
                    print('  c. Return to summary')
                    section = ask('Choose 1, 2, or c', '1').lower()
                    if section == '1':
                        edit_detection_parameters(config, ask_first=False)
                        break
                    if section == '2':
                        edit_cluster_settings(config, ask)
                        break
                    if section == 'c':
                        break
                    print('Choose 1, 2, or c.')
            else:
                edit_detection_parameters(config, ask_first=False)
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y to run, n to edit, or q to quit.')
            continue
        ensure_aws_authenticated(config, ask)
        try:
            _ui.running('Interest point detection')
            if config['execution_backend'] == 'aws_cpu':
                run_aws_detection(config)
            else:
                run_local_detection(config)
            _ui.complete('Interest point detection')
            return
        except ClusterRunError as error:
            print(f'AWS detection did not complete: {error}')
            print('Your settings are kept. Review the summary before retrying.')
        except Exception as error:
            if not is_aws_auth_error(error):
                raise
            print('AWS authentication failed. Your settings are kept.')
            ensure_aws_authenticated(config, ask, show_help=True)
            print('Review and confirm again to restart this run.')
