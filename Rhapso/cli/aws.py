"""Run detection using the existing AWS Ray cluster launcher."""

from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import uuid

import yaml


DEFAULT_CLUSTER = (
    Path(__file__).resolve().parent.parent
    / "pipelines/ray/aws/config/dev/alignment_cluster_sean.yml"
)
DEFAULT_REMOTE_PYTHON = "/home/ubuntu/rhapso-py311/bin/python"

DETECTION_KEYS = (
    "dsxy", "dsz", "min_intensity", "max_intensity", "sigma", "threshold",
    "median_filter", "combine_distance", "chunks_per_bound", "max_spots",
    "overlap_only", "file_type", "image_file_prefix", "xml_output_file_path",
    "n5_output_file_prefix",
)



class ClusterRunError(RuntimeError):
    pass


def read_cluster(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            cluster = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError("Could not read the cluster YAML.") from error

    if not isinstance(cluster, dict) or not cluster.get("cluster_name"):
        raise ValueError("The YAML needs a cluster_name.")

    provider = cluster.get("provider")
    if not isinstance(provider, dict) or provider.get("type") != "aws":
        raise ValueError("Choose a Ray cluster YAML with provider.type: aws.")

    for node in cluster.get("available_node_types", {}).values():
        if node.get("resources", {}).get("GPU", 0):
            raise ValueError("Choose a CPU cluster configuration.")

    return cluster





def _run_aws_detection_base(config):
    from Rhapso.cli.components import detection_program
    cluster = Path(config['aws_cluster_config']).expanduser().resolve()
    try:
        current = read_cluster(cluster)
    except ValueError as error:
        raise ClusterRunError(str(error)) from error
    if current['cluster_name'] != config['aws_cluster_name']:
        raise ClusterRunError('The cluster name changed since setup. Restart setup to review it.')
    ray_command = shutil.which('ray')
    if ray_command is None:
        raise ClusterRunError('The ray command is unavailable in this environment.')
    job = config.get('_aws_job')
    if job is not None:
        if any((not str(location).startswith('s3://') for location in job['locations'])):
            raise ClusterRunError('AWS pipeline locations must use S3.')
        parameters = job['parameters']
        program = job['script']
    else:
        for key in ('image_file_prefix', 'xml_file_path_detection', 'xml_output_file_path', 'n5_output_file_prefix'):
            if not str(config[key]).startswith('s3://'):
                raise ClusterRunError(f'AWS detection currently requires an S3 location for {key}.')
        if config['run_generate_xml']:
            from Rhapso.util.generate_xml_from_zarr import GenerateXML
            print('Generating input XML from Zarr metadata...')
            GenerateXML(dataset_path=config['image_file_prefix'], output_xml_path=config['xml_file_path_detection'], channel=config['channel']).run()
        parameters = {key: config[key] for key in DETECTION_KEYS}
        parameters['xml_file_path'] = config['xml_file_path_detection']
        program = detection_program()
    identifier = uuid.uuid4().hex
    remote_config = f'/tmp/rhapso-run-{identifier}.yml'
    remote_script = f'/tmp/rhapso-run-{identifier}.py'

    def run(arguments, check=True):
        return subprocess.run([ray_command, *arguments], check=check, cwd=str(config.get('aws_cluster_working_directory', cluster.parent)))
    cleanup_ok = True
    with tempfile.TemporaryDirectory(prefix='rhapso-run-') as directory:
        local_config = Path(directory) / 'parameters.yml'
        local_script = Path(directory) / 'driver.py'
        local_config.write_text(yaml.safe_dump(parameters, sort_keys=False), encoding='utf-8')
        local_script.write_text(program, encoding='utf-8')
        try:
            print('Starting/updating the selected AWS Ray cluster...')
            config['_aws_start_attempted'] = True
            run(['up', str(cluster), '-y'])
            print('Uploading pipeline settings and driver...')
            run(['rsync-up', str(cluster), str(local_config), remote_config])
            run(['rsync-up', str(cluster), str(local_script), remote_script])
            command = shlex.join([config['aws_remote_python'], remote_script, remote_config])
            print(f"Running {config.get('pipeline', 'interest point detection')} on the AWS cluster...")
            run(['exec', str(cluster), command])
        except (OSError, subprocess.CalledProcessError) as error:
            raise ClusterRunError('A cluster command failed; see the output above.') from error
        finally:
            print('Shutting down the selected AWS Ray cluster...')
            try:
                result = run(['down', str(cluster), '-y'], check=False)
                config['_aws_cleanup_succeeded'] = result.returncode == 0
                if result.returncode:
                    cleanup_ok = False
                    print('Shutdown failed. From the cluster YAML directory, run:')
                    print(shlex.join([ray_command, 'down', str(cluster), '-y']))
            except OSError:
                cleanup_ok = False
                print('Could not launch shutdown. Run ray down with the selected cluster YAML.')
    if not cleanup_ok:
        raise ClusterRunError('Processing finished, but shutdown failed. Use the shutdown command above.')
    print(f"AWS {config.get('pipeline', 'interest point detection')} finished.")

def collect_cluster_settings(ask):
    import hashlib
    from copy import deepcopy
    from Rhapso.cli.cluster import initialize, edit_cluster_settings

    path = DEFAULT_CLUSTER.expanduser().resolve()
    cluster = read_cluster(path)
    contents = path.read_bytes()

    if yaml.safe_load(contents) != cluster:
        raise ValueError("Cluster YAML changed while loading. Restart Rhapso.")

    config = {
        "aws_cluster_config": str(path),
        "aws_remote_python": DEFAULT_REMOTE_PYTHON,
        "aws_shutdown_after_run": True,
    }
    initialize(config, cluster)

    config["_aws_cluster_baseline"] = deepcopy(config["_aws_cluster"])
    config["_aws_cluster_source_hash"] = hashlib.sha256(contents).hexdigest()

    print()
    print("AWS CPU CLUSTER")
    print(f"Cluster defaults: {path}")
    print("Cluster changes made in the editor are saved on Continue.")
    print("The selected cluster will be shut down after the run.")

    while True:
        answer = ask("Update cluster settings? y/N", "n").lower()
        if answer in {"n", "no"}:
            return config
        if answer in {"y", "yes"}:
            edit_cluster_settings(config, ask)
            return config
        print("Please enter y or n.")


def run_aws_pipeline(config):
    from Rhapso.cli.cluster import validate, initialize

    if "_aws_cluster" not in config:
        initialize(config, read_cluster(config["aws_cluster_config"]))

    validate(config["_aws_cluster"])
    directory = str(
        Path(config["aws_cluster_config"]).expanduser().resolve().parent
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=".rhapso-cluster-",
        suffix=".yml",
        dir=directory,
        encoding="utf-8",
        delete=False,
    ) as handle:
        yaml.safe_dump(config["_aws_cluster"], handle, sort_keys=False)
        effective_path = Path(handle.name)

    effective = dict(config)
    effective.update(
        aws_cluster_config=str(effective_path),
        aws_cluster_working_directory=directory,
        _aws_start_attempted=False,
        _aws_cleanup_succeeded=False,
    )

    try:
        return _run_aws_detection_base(effective)
    finally:
        if (
            not effective["_aws_start_attempted"]
            or effective["_aws_cleanup_succeeded"]
        ):
            effective_path.unlink(missing_ok=True)
        else:
            print(f"Cluster configuration retained for cleanup: {effective_path}")
            print(f"From {directory}, run:")
            print(shlex.join([
                shutil.which("ray") or "ray",
                "down", str(effective_path), "-y",
            ]))

def run_aws_detection(config):
    return run_aws_pipeline(config)
