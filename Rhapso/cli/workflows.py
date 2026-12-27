"""Configure and run the remaining Rhapso catalog pipelines."""
from Rhapso.cli import ui as _ui
from copy import deepcopy
import inspect
import math
RECIPES = {6: ('Multiscale', ('multiscale',)), 7: ('Interest point alignment', ('detection', 'matching', 'solver')), 8: ('Phase correlation alignment', ('phase', 'solver')), 9: ('Fusion + multiscale', ('fusion', 'multiscale'))}
MULTI_FIELDS = ('chunk_size', 'voxel_size', 'n_lvls', 'scale_factor', 'base_level', 'compressor_cname', 'compressor_clevel', 'compressor_shuffle')

def multiscale_valid(config):
    for key in ('chunk_size', 'voxel_size'):
        value = config[key]
        if not isinstance(value, list) or len(value) != 3 or any((type(item) not in {int, float} or not math.isfinite(item) or item <= 0 or (key == 'chunk_size' and type(item) is not int) for item in value)):
            raise ValueError(f'{key} requires three positive ZYX values (integers for chunks).')
    for key, minimum in (('n_lvls', 1), ('base_level', 0)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}.')
    factors = config['scale_factor']
    if not isinstance(factors, list) or len(factors) != config['n_lvls'] - 1 or any((not isinstance(factor, list) or len(factor) != 3 or any((type(value) is not int or value < 1 for value in factor)) for factor in factors)):
        raise ValueError('scale_factor needs n_lvls - 1 entries, each containing three positive ZYX integers.')
    if type(config['compressor_clevel']) is not int or not 0 <= config['compressor_clevel'] <= 9:
        raise ValueError('compressor_clevel must be an integer from 0 to 9.')
    if config['compressor_cname'] not in {'zstd', 'lz4', 'lz4hc', 'zlib', 'blosclz', 'snappy'}:
        raise ValueError('Unsupported compressor_cname.')
    if config['compressor_shuffle'] not in {'noshuffle', 'shuffle', 'bitshuffle'}:
        raise ValueError('Unsupported compressor_shuffle.')

def fill(defaults, fields):
    missing = [key for key in fields if key not in defaults]
    if missing:
        raise ValueError('Missing template defaults: ' + ', '.join(missing))
    return {key: deepcopy(defaults[key]) for key in fields}

def make_steps(number, defaults):
    from Rhapso.cli import DETECTION_DEFAULT_KEYS
    from Rhapso.cli import alignment_stages as stages
    from Rhapso.cli import matching as matching
    from Rhapso.cli import fusion as fusion
    steps = []
    for kind in RECIPES[number][1]:
        if kind == 'detection':
            config = fill(defaults, DETECTION_DEFAULT_KEYS)
        elif kind == 'matching':
            config = {}
            for key in matching.PARAMETER_KEYS:
                source = 'regularization_weight_matching_rigid' if key == 'regularization_weight' else key + '_rigid'
                config[key] = fill(defaults, (source,))[source]
        elif kind == 'phase':
            config = fill(defaults.get('phase_correlation', {}), stages.PHASE_FIELDS)
        elif kind == 'solver':
            if number == 8:
                config = fill(defaults.get('phase_correlation_solver', {}), stages.SOLVER_FIELDS)
            else:
                config = {}
                for key in stages.SOLVER_FIELDS:
                    source = 'run_type_solver_rigid' if key == 'run_type' else 'regularization_weight_solver_rigid' if key == 'regularization_weight' else key + '_rigid' if key in {'relative_threshold', 'absolute_threshold', 'max_cleanup_rounds', 'fixed_tile'} else key
                    config[key] = fill(defaults, (source,))[source]
        elif kind == 'fusion':
            config = fill(defaults.get('fusion', {}), fusion.FIELDS)
        else:
            config = fill(defaults.get('multiscale', {}), MULTI_FIELDS)
        steps.append({'kind': kind, 'config': config})
    return steps

def locations(job, steps, ask):
    if job['_number'] in {6, 7}:
        _ui.section('SETUP / INPUT & OUTPUT')
    from Rhapso.cli import alignment_stages as stages
    number = job['_number']
    if number in {7, 8}:
        job.update(_stage='phase')
        if number == 7:
            job['run_generate_xml'] = job['input_type'] == 'zarr'
            fields = (('image_file_prefix', 'Image directory / Zarr store'), ('n5_output_path', 'Interest point alignment output directory'))
            if not job['run_generate_xml']:
                fields = (('xml_input_path', 'Existing TIFF input XML'),) + fields
            for key, label in fields:
                value = stages.read_location(job, ask, label, job.get(key))
                job[key] = value if key == 'xml_input_path' else value.rstrip('/') + '/'
            if job['run_generate_xml']:
                while True:
                    value = ask('Channel name for XML generation', job.get('xml_channel')).strip()
                    if value:
                        job['xml_channel'] = value
                        break
                    print('Enter the image channel name, for example 561.')
        else:
            stages.edit_locations(job, ask)
    elif number == 9:
        from Rhapso.cli.fusion import edit_locations
        edit_locations(job, ask)
    else:
        job['zarr_path'] = stages.read_location(job, ask, 'Existing Zarr store', job.get('zarr_path')).rstrip('/')
    if number in {6, 9}:
        from Rhapso.cli.auth import ensure_aws_authenticated
        ensure_aws_authenticated(job, ask)
        config = steps[-1]['config']
        origin = {key: job[key] for key in ('aligned_xml_path', 'zarr_path') if key in job}
        config['voxel_size'] = _metadata_voxel_size(origin, config['base_level'])
        config['_voxel_source'] = origin
    link(job, steps)

def link(job, steps):
    from Rhapso.cli import alignment_stages as stages
    number = job['_number']
    if number in {7, 8}:
        stages.resolve_outputs(job)
    root = job.get('n5_output_path', '').rstrip('/')
    for step in steps:
        kind, config = (step['kind'], step['config'])
        config['execution_backend'] = job['execution_backend']
        if kind == 'detection':
            config.update(file_type=job['input_type'], image_file_prefix=job['image_file_prefix'], xml_file_path=job['xml_input_path'], n5_output_file_prefix=root + '/', xml_output_file_path=root + '/rhapso-detection.xml')
        elif kind == 'matching':
            config.update(input_type=job['input_type'], xml_input_path=root + '/rhapso-detection.xml', n5_output_path=root + '/')
        elif kind == 'phase':
            config.update(_stage='phase', input_type=job['input_type'], xml_input_path=job['xml_input_path'], image_file_prefix=job['image_file_prefix'], n5_output_path=root + '/')
        elif kind == 'solver':
            config.update(_stage='solver', n5_input_path=root + '/', output_directory=root + '/', xml_file_path=job['xml_input_path'] if number == 8 else root + '/rhapso-detection.xml')
            stages.resolve_outputs(config)
        elif kind == 'fusion':
            config.update({key: job[key] for key in ('aligned_xml_path', 'zarr_input_prefix', 'output_path')})
        else:
            config['zarr_path'] = job['output_path'] if number == 9 else job['zarr_path']

def parameters(step):
    from Rhapso.cli import DETECTION_DEFAULT_KEYS
    from Rhapso.cli import alignment_stages as stages
    from Rhapso.cli import matching as matching
    from Rhapso.cli.fusion import FIELDS, PATHS
    kind, config = (step['kind'], step['config'])
    if kind == 'detection':
        keys = DETECTION_DEFAULT_KEYS + ('file_type', 'xml_file_path', 'image_file_prefix', 'xml_output_file_path', 'n5_output_file_prefix')
    elif kind == 'matching':
        keys = matching.PARAMETER_KEYS + ('xml_input_path', 'n5_output_path', 'input_type')
    elif kind in {'phase', 'solver'}:
        return stages.arguments(config)
    elif kind == 'fusion':
        keys = PATHS + FIELDS
    else:
        keys = ('zarr_path',) + MULTI_FIELDS
    return {key: config[key] for key in keys}

def validate(job, steps):
    from Rhapso.cli import alignment_stages as stages
    from Rhapso.cli import matching as matching
    from Rhapso.cli import fusion as fusion
    link(job, steps)
    for step in steps:
        kind, config = (step['kind'], step['config'])
        if kind in {'phase', 'solver'}:
            stages.validate(config)
        elif kind == 'matching':
            matching.validate(config)
        elif kind == 'fusion':
            fusion.validate(config)
        elif kind == 'multiscale':
            multiscale_valid(config)
            if job['_number'] == 9 and config['base_level'] != 0:
                raise ValueError('Fusion produces level 0; use base_level=0 for Fusion + multiscale.')
        else:
            for key in ('dsxy', 'dsz', 'chunks_per_bound', 'max_spots'):
                if type(config[key]) is not int or config[key] < 1:
                    raise ValueError(f'{key} must be a positive integer.')
            for key in ('min_intensity', 'max_intensity', 'sigma', 'threshold', 'combine_distance', 'median_filter'):
                if type(config[key]) not in {int, float} or not math.isfinite(config[key]):
                    raise ValueError(f'{key} must be finite.')
            if config['sigma'] <= 0 or config['max_intensity'] <= config['min_intensity']:
                raise ValueError('Use positive sigma and max_intensity > min_intensity.')
            if any((config[key] < 0 for key in ('threshold', 'combine_distance', 'median_filter'))):
                raise ValueError('Detection thresholds, distances, and filter sizes must be nonnegative.')
            if type(config['overlap_only']) is not bool:
                raise ValueError('overlap_only must be true or false.')

def edit_step(step, ask):
    kind, config = (step['kind'], step['config'])
    if kind == 'detection':
        from Rhapso.cli import edit_detection_parameters
        edit_detection_parameters(config, ask_first=False)
    elif kind == 'matching':
        from Rhapso.cli.matching import edit_parameters
        edit_parameters(config, ask, ask_first=False)
    elif kind in {'phase', 'solver'}:
        from Rhapso.cli.alignment_stages import edit_parameters
        edit_parameters(config, ask, ask_first=False)
    elif kind == 'fusion':
        from Rhapso.cli.fusion import edit_parameters
        edit_parameters(config, ask, ask_first=False)
    else:
        import yaml
        while True:
            _ui.heading('\nMULTISCALE PARAMETERS (chunk_size and voxel_size use ZYX)')
            for index, key in enumerate(MULTI_FIELDS, 1):
                print(f'  {index:>2}. {key:<24} {config[key]}')
            choice = ask('Choose a parameter number, or c to continue', 'c').lower()
            try:
                if choice == 'c':
                    multiscale_valid(config)
                    return
                index = int(choice)
                if not 1 <= index <= len(MULTI_FIELDS):
                    raise ValueError('Choose a displayed number or c.')
                key = MULTI_FIELDS[index - 1]
                raw = ask(f'New value for {key}', str(config[key]))
                value = raw if key in {'compressor_cname', 'compressor_shuffle'} else yaml.safe_load(raw)
                if key == "base_level" and "_voxel_source" in config:
                    config["voxel_size"] = _metadata_voxel_size(config["_voxel_source"], value)
                config[key] = value
            except (ValueError, TypeError, yaml.YAMLError) as error:
                print(f'Invalid setting: {error}')

from Rhapso.cli.components import component_steps, run_steps

def execute(job, steps, ask):
    if job['_number'] in {6, 9}:
        from Rhapso.cli.auth import ensure_aws_authenticated
        from Rhapso.cli.fusion import run_existing_fusion, preflight
        ensure_aws_authenticated(job, ask)
        if job['_number'] == 9:
            preflight(job)
        payload = [{'kind': step['kind'], 'parameters': parameters(step)} for step in steps]
        return run_existing_fusion(job, payload)
    from Rhapso.cli.auth import ensure_aws_authenticated
    from Rhapso.cli import alignment_stages as stages
    ensure_aws_authenticated(job, ask)
    if job['_number'] in {7, 8}:
        stages.preflight(job)
    elif job['_number'] == 9:
        from Rhapso.cli.fusion import preflight
        preflight(job)
    payload = component_steps(job, steps, parameters)
    if job['execution_backend'] == 'local':
        run_steps(payload, 'local')
    else:
        from Rhapso.cli.aws import run_aws_pipeline
        script = 'import sys, yaml\n' + inspect.getsource(run_steps) + '\n' + "with open(sys.argv[1], encoding='utf-8') as handle:\n" + '    steps = yaml.safe_load(handle)\n' + "run_steps(steps, 'auto')\n"
        paths = {'aligned_xml_path', 'alignment_base', 'image_file_prefix', 'metrics_output_path', 'n5_input_path', 'n5_output_file_prefix', 'n5_output_path', 'output_path', 'post_xml_path', 'pre_xml_path', 'qc_csv_path', 'solver_history_path', 'solver_metrics_path', 'xml_file_path', 'xml_file_path_output', 'xml_input_path', 'xml_output_file_path', 'xml_path', 'zarr_input_prefix', 'zarr_path'}
        effective = dict(job)
        effective['_aws_job'] = {'parameters': payload, 'script': script, 'locations': [value for step in payload for (key, value) in step['parameters'].items() if key in paths and value]}
        run_aws_pipeline(effective)

def configure_workflow(number):
    import yaml
    from Rhapso.cli import ask, TEMPLATE_PATH, Cancelled
    from Rhapso.cli.alignment_stages import choose
    from Rhapso.cli.auth import is_aws_auth_error, ensure_aws_authenticated
    defaults = yaml.safe_load(TEMPLATE_PATH.read_text())
    if not isinstance(defaults, dict):
        raise ValueError('The CLI default template must be a mapping.')
    job = {'pipeline': RECIPES[number][0], '_number': number}
    if number in {7, 8}:
        value = choose(ask, 'Choose image format', {'1': 'Zarr', '2': 'TIFF'})
        job['input_type'] = 'zarr' if value == '1' else 'tiff'
    backend = choose(ask, 'Run on', {'1': 'Local machine', '2': 'AWS CPU cluster'})
    job['execution_backend'] = 'local' if backend == '1' else 'aws_cpu'
    if backend == '2':
        if number in {6, 9}:
            from Rhapso.cli.fusion import collect_fusion_cluster_settings as collect_cluster_settings
        else:
            from Rhapso.cli.aws import collect_cluster_settings
        job.update(collect_cluster_settings(ask))
    steps = make_steps(number, defaults)
    locations(job, steps, ask)
    if number == 7:
        _ui.note('Interest point alignment uses the first-pass matching and solver defaults.')
    _ui.section('SETUP / PARAMETERS')
    while True:
        answer = ask('Update default pipeline parameters for this run? y/N', 'n').lower()
        if answer in {'y', 'yes', 'n', 'no'}:
            break
        print('Please enter y or n.')
    edit = answer in {'y', 'yes'}
    while True:
        link(job, steps)
        if edit:
            options = {str(index): step['kind'].replace('_', ' ').title() + ' parameters' for index, step in enumerate(steps, 1)}
            options.update(i='Input / output locations', c='Continue to run summary')
            if backend == '2':
                options['a'] = 'AWS cluster settings'
            choice = choose(ask, 'Choose a section', options)
            if choice == 'i':
                locations(job, steps, ask)
            elif choice == 'a':
                from Rhapso.cli.cluster import edit_cluster_settings
                edit_cluster_settings(job, ask)
            elif choice != 'c':
                edit_step(steps[int(choice) - 1], ask)
            else:
                edit = False
            continue
        _ui.summary(job, job['pipeline'], [(step['kind'], parameters(step)) for step in steps])
        print('Existing output files may be replaced. Retry starts the whole pipeline again.')
        if backend == '2':
            print('One AWS cluster is used for the sequence and shut down afterward; the solver runs on its head.')
        answer = ask('Run this pipeline? y = run, n = edit', 'n').lower()
        if answer in {'n', 'no'}:
            edit = True
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y, n, or q.')
            continue
        try:
            _ui.running(job['pipeline'])
            validate(job, steps)
            execute(job, steps, ask)
            _ui.complete(job['pipeline'])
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
                print(f'Pipeline did not complete: {type(error).__name__}: {error}')
            print('Your settings are kept. Review and confirm again to retry.')


def _metadata_voxel_size(source, base_level):
    import json
    import math
    import xml.etree.ElementTree as ET
    import fsspec

    if type(base_level) is not int or base_level < 0:
        raise ValueError("base_level must be a nonnegative integer.")

    def unit_factor(unit):
        if not unit:
            raise ValueError("Spatial units are missing from the voxel metadata.")
        unit = str(unit).strip().lower().replace("µ", "u").replace("μ", "u")
        units = {
            "um": 1.0, "micrometer": 1.0, "micrometre": 1.0,
            "nm": 0.001, "nanometer": 0.001, "nanometre": 0.001,
            "mm": 1000.0, "millimeter": 1000.0, "millimetre": 1000.0,
            "m": 1000000.0, "meter": 1000000.0, "metre": 1000000.0,
        }
        if unit not in units and unit.endswith("s"):
            unit = unit[:-1]
        if unit not in units:
            raise ValueError(f"Unsupported spatial unit: {unit!r}")
        return units[unit]

    def checked(values):
        result = [float(value) for value in values]
        if len(result) != 3 or any(not math.isfinite(v) or v <= 0 for v in result):
            raise ValueError("Voxel metadata must contain three finite positive spatial scales.")
        return result

    if source.get("aligned_xml_path"):
        if base_level != 0:
            raise ValueError("Fusion produces level 0; use base_level=0 for Fusion + multiscale.")
        with fsspec.open(source["aligned_xml_path"], "rb", skip_instance_cache=True) as handle:
            root = ET.parse(handle).getroot()
        for element in root.iter():
            element.tag = element.tag.split("}")[-1]
        sizes = []
        for setup in root.findall(".//ViewSetup"):
            voxel = setup.find("voxelSize")
            if voxel is None or not voxel.findtext("size"):
                raise ValueError("Every XML ViewSetup needs voxelSize/size.")
            factor = unit_factor(voxel.findtext("unit"))
            sizes.append(checked(float(v) * factor for v in voxel.findtext("size").split()))
        if not sizes:
            raise ValueError("No ViewSetup voxel sizes were found in the aligned XML.")
        if any(not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=0.0)
                       for a, b in zip(sizes[0], values)) for values in sizes[1:]):
            raise ValueError("XML views have different voxel sizes; a single output scale is ambiguous.")
        result = sizes[0][::-1]
        print(f"Voxel size ZYX (micrometers), read from aligned XML: {result}")
        return result

    store = source["zarr_path"].rstrip("/")
    attributes = None
    for name in ("zarr.json", ".zattrs"):
        try:
            with fsspec.open(store + "/" + name, "r", skip_instance_cache=True) as handle:
                document = json.load(handle)
        except FileNotFoundError:
            continue
        attributes = document.get("attributes", {}) if name == "zarr.json" else document
        attributes = dict(attributes, **attributes.get("ome", {}))
        if attributes.get("multiscales"):
            break
    if not attributes or len(attributes.get("multiscales", [])) != 1:
        raise ValueError("Expected one OME multiscale image in the selected Zarr store.")
    multiscale = attributes["multiscales"][0]
    axes = multiscale.get("axes", [])
    names = [a if isinstance(a, str) else a["name"] for a in axes]
    if len(set(names)) != len(names) or not all(a in names for a in ("z", "y", "x")):
        raise ValueError("Zarr metadata must identify distinct X, Y and Z axes.")
    levels = [item for item in multiscale.get("datasets", [])
              if str(item["path"]).strip("/") == str(base_level)]
    if len(levels) != 1:
        raise ValueError(f"Zarr metadata has no unique dataset for base_level={base_level}.")
    scales = [1.0] * len(axes)
    found = False
    transforms = list(levels[0].get("coordinateTransformations", []))
    transforms += list(multiscale.get("coordinateTransformations", []))
    for transform in transforms:
        if transform.get("type") == "translation":
            continue
        if transform.get("type") != "scale":
            raise ValueError("Unsupported Zarr coordinate transformation.")
        values = transform["scale"]
        if len(values) != len(axes):
            raise ValueError("Zarr scale vector does not match its axes.")
        scales = [a * float(b) for a, b in zip(scales, values)]
        found = True
    if not found:
        raise ValueError("Zarr metadata has no physical scale transformation.")
    result = []
    for axis in ("z", "y", "x"):
        index = names.index(axis)
        unit = axes[index].get("unit") if isinstance(axes[index], dict) else None
        result.append(scales[index] * unit_factor(unit))
    result = checked(result)
    print(f"Voxel size ZYX (micrometers), read from Zarr level {base_level}: {result}")
    return result
