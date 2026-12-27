"""CLI component execution with shared evaluation hooks."""


def _defaults():
    import yaml
    from Rhapso.cli import TEMPLATE_PATH
    values = yaml.safe_load(TEMPLATE_PATH.read_text())
    if not isinstance(values, dict):
        raise ValueError("The CLI parameter template must contain a YAML mapping.")
    return values


def _vector(values, key):
    import math
    value = values.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        type(v) not in {int, float} or not math.isfinite(v) or v <= 0 for v in value
    ):
        raise ValueError(f"{key} needs three positive finite XYZ values in the CLI template.")
    return list(value)


def detection_step(parameters):
    return {"kind": "detection", "parameters": parameters, "evaluation": {
        "downsample_xyz": _vector(_defaults(), "detection_qc_downsample_xyz"),
    }}


def solver_step(parameters, evaluation_type, image_file_prefix=None, match_type=None):
    if evaluation_type not in {"interest_points", "phase_correlation"}:
        raise ValueError("Solver evaluation must specify interest_points or phase_correlation.")
    evaluation = {"type": evaluation_type}
    if evaluation_type == "interest_points":
        defaults = _defaults()
        evaluation.update(
            downsample_xyz=_vector(defaults, "downsample_xyz"),
            matching_qc_downsample_xyz=_vector(defaults, "matching_qc_downsample_xyz"),
            image_file_prefix=image_file_prefix, match_type=match_type,
        )
    return {"kind": "solver", "parameters": parameters, "evaluation": evaluation}


def stage_evaluation(config):
    if config["_stage"] == "phase":
        return None
    presets = {
        "Phase-correlation translation": "phase_correlation",
        "First pass": "interest_points",
        "Affine refinement": "interest_points",
        "Split affine": "interest_points",
    }
    evaluation_type = config.get("_evaluation_type") or presets.get(config.get("defaults_preset"))
    return solver_step({}, evaluation_type, config.get("image_file_prefix"))["evaluation"]


def stage_step(config, parameters):
    return {"kind": config["_stage"], "parameters": parameters,
            "evaluation": stage_evaluation(config)}


def component_steps(job, steps, parameter_reader):
    payload = [{"kind": step["kind"], "parameters": parameter_reader(step)} for step in steps]
    by_kind = {step["kind"]: step["parameters"] for step in payload}
    result = []
    for step in payload:
        kind, parameters = step["kind"], step["parameters"]
        if kind == "detection":
            step = detection_step(parameters)
        elif kind == "solver":
            if "phase" in by_kind:
                step = solver_step(parameters, "phase_correlation")
            elif "matching" in by_kind:
                step = solver_step(parameters, "interest_points",
                                   by_kind.get("detection", {}).get("image_file_prefix", job.get("image_file_prefix")),
                                   by_kind["matching"]["match_type"])
            else:
                raise ValueError("The combined solver needs an explicit alignment component context.")
        result.append(step)
    return result


def remote_program(kind, evaluation):
    import inspect
    return (
        "import sys, yaml\n" + inspect.getsource(run_steps) + "\n"
        "with open(sys.argv[1], encoding='utf-8') as handle:\n"
        "    parameters = yaml.safe_load(handle)\n"
        f"run_steps([{{'kind': {kind!r}, 'parameters': parameters, 'evaluation': {evaluation!r}}}], 'auto')\n"
    )


def detection_program():
    return remote_program("detection", detection_step({})["evaluation"])


def run_steps(steps, address):

    def evaluate(kind, values, context):
        if context is None:
            raise ValueError(f'Missing evaluation context for CLI component {kind}.')
        if kind == 'detection':
            from Rhapso.evaluation.interest_point.detection_qc import DetectionQC
            print('Running DetectionQC', flush=True)
            DetectionQC(xml_file_path=values['xml_output_file_path'], alignment_base=values['n5_output_file_prefix'], image_file_prefix=values['image_file_prefix'], downsample_xyz=context['downsample_xyz']).run()
            return
        base = values['n5_input_path'].rstrip('/')
        history = values['n5_input_path'] + values['run_type'] + '-solver_metrics.txt'
        if context['type'] == 'phase_correlation':
            from Rhapso.evaluation.ph_corr.run_metrics import RunMetrics
            print('Running phase correlation metrics', flush=True)
            RunMetrics(solver_metrics_path=history, xml_path=values['xml_file_path_output'], output_path=base + '/qc/rigid').run_alignment_metrics()
            return
        if context['type'] != 'interest_points':
            raise ValueError('Unknown solver evaluation type.')
        from Rhapso.evaluation.interest_point.matching_metrics import MatchingMetrics
        from Rhapso.evaluation.interest_point.matching_qc import MatchingQC
        model = context.get('match_type')
        if model is None:
            with fsspec.open(base + '/matches/manifest.json', 'r', skip_instance_cache=True) as handle:
                model = json.load(handle)['match_type']
        model = str(model).strip().lower()
        split = model in {'split', 'split-affine'}
        metrics = dict(pre_xml_path=values['xml_file_path'], post_xml_path=values['xml_file_path_output'], alignment_base=values['n5_input_path'], downsample_xyz=context['downsample_xyz'], match_type=model, solver_history_path=history)
        if split:
            metrics['split_xml_path'] = values['xml_file_path']
        print('Running MatchingMetrics', flush=True)
        MatchingMetrics(**metrics).run()
        print('Running MatchingQC', flush=True)
        MatchingQC(pre_xml_path=values['xml_file_path'], post_xml_path=values['xml_file_path_output'], alignment_base=values['n5_input_path'], image_file_prefix=context.get('image_file_prefix'), downsample_xyz=context['matching_qc_downsample_xyz'], match_type=model, solver_metrics_path=history, split=split, point_label='beads_split' if split else 'beads').run()
    import importlib
    import inspect
    import json
    import os
    from pathlib import Path
    import xml.etree.ElementTree as ET
    import fsspec
    import ray
    classes = {'detection': ('interest_point_detection', 'InterestPointDetection'), 'matching': ('interest_point_matching', 'InterestPointMatching'), 'phase': ('phase_correlation', 'PhaseCorrelation'), 'solver': ('solver', 'Solver'), 'fusion': ('affine_fusion', 'AffineFusion'), 'multiscale': ('multiscale', 'MultiScale')}
    prepared = []
    for step in steps:
        kind = step['kind']
        (module, name) = classes[kind]
        cls = getattr(importlib.import_module(module if module.startswith('Rhapso.') else 'Rhapso.pipelines.ray.' + module), name)
        values = dict(step['parameters'])
        signature = inspect.signature(cls)
        if kind == 'detection' and 'run_type' in signature.parameters:
            values['run_type'] = 'ray'
        if kind == 'matching' and 'image_file_prefix' in signature.parameters:
            values['image_file_prefix'] = ''
        signature.bind(**values)
        prepared.append((kind, cls, values, step.get('evaluation')))
    owns_ray = not ray.is_initialized()
    if prepared[0][0] == 'fusion' and (not owns_ray):
        raise RuntimeError('Restart rhapso before fusion; its class initializes Ray itself.')
    previous = os.environ.get('RAY_ADDRESS')
    os.environ['RAY_ADDRESS'] = address
    needs_ray = any((kind in {'detection', 'matching', 'phase', 'multiscale'} or (kind == 'solver' and (context or {}).get('type') == 'interest_points') for (kind, cls, values, context) in prepared))
    try:
        if (owns_ray and prepared[0][0] != 'fusion') and needs_ray:
            ray.init(address=address)
        for (index, (kind, cls, values, evaluation)) in enumerate(prepared, 1):
            print(f'\n[{index}/{len(prepared)}] Starting {kind}', flush=True)
            if kind in {'matching', 'solver'}:
                xml = values['xml_input_path'] if kind == 'matching' else values['xml_file_path']
                with fsspec.open(xml, 'rb', skip_instance_cache=True) as handle:
                    ET.parse(handle)
            if kind == 'matching':
                with fsspec.open(values['n5_output_path'].rstrip('/') + '/manifest.json', 'r', skip_instance_cache=True) as handle:
                    manifest = json.load(handle)
                if not isinstance(manifest, dict) or not isinstance(manifest.get('points'), dict) or (not manifest['points']):
                    raise ValueError('Detection produced no point manifest entries; matching was not started.')
            for key in ('xml_output_file_path', 'xml_file_path_output', 'metrics_output_path', 'qc_csv_path'):
                value = values.get(key)
                if value and (not value.startswith('s3://')):
                    Path(value).parent.mkdir(parents=True, exist_ok=True)
            for key in ('n5_output_file_prefix', 'n5_output_path'):
                value = values.get(key)
                if value and (not value.startswith('s3://')):
                    Path(value).mkdir(parents=True, exist_ok=True)
            pipeline = cls(**values)
            if kind == 'phase':
                result = pipeline.match()
                if result is not None and len(result) == 0:
                    raise ValueError('No phase-correlation correspondences survived; solver was not started.')
            else:
                pipeline.run()
            if kind in {'detection', 'solver'}:
                evaluate(kind, values, evaluation)
            print(f'[{index}/{len(prepared)}] Finished {kind}', flush=True)
    finally:
        try:
            if owns_ray and ray.is_initialized():
                ray.shutdown()
        finally:
            if previous is None:
                os.environ.pop('RAY_ADDRESS', None)
            else:
                os.environ['RAY_ADDRESS'] = previous
