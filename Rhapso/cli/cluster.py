"""Numbered editor for the default AWS cluster configuration."""
from Rhapso.cli import ui as _ui

from copy import deepcopy
from pathlib import Path


def get_value(tree, path, default=None):
    try:
        for key in path:
            tree = tree[key]
        return tree
    except (KeyError, IndexError, TypeError):
        return default


def set_value(tree, path, value):
    parents = []

    for key in path[:-1]:
        if isinstance(tree, dict) and (key not in tree or tree[key] is None):
            tree[key] = {}
        parents.append((tree, key))
        tree = tree[key]

    if value is None:
        tree.pop(path[-1], None)
        for parent, key in reversed(parents):
            if isinstance(parent[key], dict) and not parent[key]:
                del parent[key]
            else:
                break
    else:
        tree[path[-1]] = value


def fields(config):
    cluster = config["_aws_cluster"]
    result = []

    def add(label, tree, path, kind="str", optional=False):
        result.append((label, tree, path, kind, optional))

    for label, path, kind, optional in (
        ("cluster_name", ("cluster_name",), "str", False),
        ("max_workers (whole cluster)", ("max_workers",), "int", False),
        ("region", ("provider", "region"), "str", False),
        ("availability_zone", ("provider", "availability_zone"), "str", True),
        ("cache_stopped_nodes", ("provider", "cache_stopped_nodes"), "bool", True),
        ("ssh_user", ("auth", "ssh_user"), "str", False),
        ("ssh_private_key", ("auth", "ssh_private_key"), "str", True),
        ("head_node_type", ("head_node_type",), "str", False),
    ):
        add(label, cluster, path, kind, optional)

    head = cluster.get("head_node_type")

    for name, node in cluster["available_node_types"].items():
        prefix = ("available_node_types", name)

        if name != head or "min_workers" in node or "max_workers" in node:
            add(
                f"{name}.min_workers",
                cluster, prefix + ("min_workers",), "int", True,
            )
            add(
                f"{name}.max_workers",
                cluster, prefix + ("max_workers",), "int", True,
            )

        for key in ("InstanceType", "ImageId", "KeyName"):
            add(
                f"{name}.{key}",
                cluster, prefix + ("node_config", key), "str", True,
            )

        profile = node.get("node_config", {}).get("IamInstanceProfile", {})
        profile_key = "Arn" if "Arn" in profile else "Name"
        add(
            f"{name}.IAM profile",
            cluster,
            prefix + ("node_config", "IamInstanceProfile", profile_key),
            "str", True,
        )

        specifications = node.get("node_config", {}).get("TagSpecifications", [])
        for i, specification in enumerate(specifications):
            for j, tag in enumerate(specification.get("Tags", [])):
                resource = specification.get("ResourceType", "instance")
                add(
                    f"{name}.tag[{resource}].{tag['Key']}",
                    cluster,
                    prefix + (
                        "node_config", "TagSpecifications", i,
                        "Tags", j, "Value",
                    ),
                )

        mappings = node.get("node_config", {}).get("BlockDeviceMappings", [])
        for i, mapping in enumerate(mappings):
            ebs = mapping.get("Ebs", {})
            for key, kind in (
                ("VolumeSize", "positive_int"),
                ("VolumeType", "str"),
                ("DeleteOnTermination", "bool"),
                ("Iops", "positive_int"),
                ("Throughput", "positive_int"),
            ):
                if key in ebs:
                    add(
                        f"{name}.disk[{i}].{key}",
                        cluster,
                        prefix + ("node_config", "BlockDeviceMappings", i, "Ebs", key),
                        kind,
                    )

    add("Python on cluster", config, ("aws_remote_python",))
    return result


def validate(cluster):
    nodes = cluster.get("available_node_types")

    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("Cluster editing requires available_node_types.")

    if cluster.get("head_node_type") not in nodes:
        raise ValueError("head_node_type must name an available node type.")

    maximum = cluster.get("max_workers")
    if type(maximum) is not int or maximum < 0:
        raise ValueError("max_workers must be a nonnegative integer.")

    minimum_total = 0
    for name, node in nodes.items():
        low = node.get("min_workers", 0)
        default_max = 0 if name == cluster["head_node_type"] else maximum
        high = node.get("max_workers", default_max)

        if (
            type(low) is not int
            or type(high) is not int
            or low < 0
            or high < low
        ):
            raise ValueError(
                f"{name}: require 0 <= min_workers <= max_workers."
            )
        minimum_total += low

    if minimum_total > maximum:
        raise ValueError("Combined worker minimums exceed cluster max_workers.")

    region = cluster.get("provider", {}).get("region", "")
    zones = cluster.get("provider", {}).get("availability_zone", "")

    if region and zones:
        if any(not zone.strip().startswith(region) for zone in zones.split(",")):
            raise ValueError("Availability zones must match the selected region.")


def refresh(config):
    cluster = config["_aws_cluster"]
    nodes = cluster["available_node_types"]

    config.update(
        aws_cluster_name=cluster["cluster_name"],
        aws_region=cluster["provider"].get("region", "Ray default"),
        aws_availability_zone=cluster["provider"].get(
            "availability_zone", "Ray default"
        ),
        aws_node_types=", ".join(
            f"{name}: {node.get('node_config', {}).get('InstanceType', 'Ray default')}"
            for name, node in nodes.items()
        ),
        aws_max_workers=cluster.get("max_workers", "Ray default"),
        aws_min_workers=sum(node.get("min_workers", 0) for node in nodes.values()),
        aws_cache_stopped_nodes=cluster["provider"].get(
            "cache_stopped_nodes", "Ray default"
        ),
    )


def initialize(config, cluster):
    cluster = deepcopy(cluster)
    workers = [
        name for name in cluster.get("available_node_types", {})
        if name != cluster.get("head_node_type")
    ]

    if "min_workers" in cluster:
        legacy = cluster.pop("min_workers")
        if len(workers) == 1:
            cluster["available_node_types"][workers[0]].setdefault(
                "min_workers", legacy
            )
        elif legacy:
            raise ValueError(
                "Set minimum workers per node type for a multi-type cluster."
            )

    for name in workers:
        cluster["available_node_types"][name].setdefault("min_workers", 0)

    config["_aws_cluster"] = cluster
    refresh(config)


def edit_cluster_settings(config, ask):
    while True:
        options = fields(config)

        print()
        _ui.heading('AWS CLUSTER SETTINGS — DEFAULT FILE')

        for number, (label, tree, path, kind, optional) in enumerate(options, 1):
            value = get_value(tree, path)
            display = "unset / Ray default" if value is None else value
            print(f"  {number:>2}. {label}: {display}")

        print("   c. Save cluster changes and continue")
        print("Enter keeps a value; '-' clears an optional field.")
        print("Cluster edits are saved on Continue. Python applies to this run.")

        choice = ask("Choose a setting number, or c to continue", "c")

        if choice.lower() == "c":
            try:
                validate(config["_aws_cluster"])
            except ValueError as error:
                print(error)
                continue
            save_cluster_defaults(config)
            refresh(config)
            return

        try:
            number = int(choice)
            if not 1 <= number <= len(options):
                raise ValueError
        except ValueError:
            print("Choose a displayed setting number, or c.")
            continue

        label, tree, path, kind, optional = options[number - 1]
        current = get_value(tree, path)
        default = "unset / Ray default" if current is None else str(current)
        raw = ask(f"New value for {label}", default)

        if raw == default:
            continue

        try:
            if raw == "-" and optional:
                value = None

            elif kind == "bool":
                choices = {
                    "true": True, "yes": True, "y": True, "1": True,
                    "false": False, "no": False, "n": False, "0": False,
                }
                if raw.lower() not in choices:
                    raise ValueError("Enter true or false.")
                value = choices[raw.lower()]

            elif kind in {"int", "positive_int"}:
                value = int(raw)
                minimum = 1 if kind == "positive_int" else 0
                if value < minimum:
                    raise ValueError("Enter a valid nonnegative count or positive disk size.")

            else:
                value = raw.strip()

            if path == ("auth", "ssh_private_key") and value:
                value = str(Path(value).expanduser().resolve())

            set_value(tree, path, value)

        except ValueError as error:
            print(f"Invalid value: {error}")

def save_cluster_defaults(config):
    import hashlib
    import os
    import stat
    import tempfile
    import yaml

    cluster = config["_aws_cluster"]

    if cluster == config.get("_aws_cluster_baseline", cluster):
        return

    path = Path(config["aws_cluster_config"]).expanduser().resolve()
    expected = config.get("_aws_cluster_source_hash")

    if (
        expected is None
        or hashlib.sha256(path.read_bytes()).hexdigest() != expected
    ):
        raise ValueError(
            "Cluster YAML changed externally. Reopen Rhapso before saving."
        )

    content = yaml.safe_dump(cluster, sort_keys=False)
    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".rhapso-defaults-",
            suffix=".yml",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)

        os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))

        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                "Cluster YAML changed externally. Reopen Rhapso before saving."
            )

        os.replace(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    config["_aws_cluster_baseline"] = deepcopy(cluster)
    config["_aws_cluster_source_hash"] = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    print(f"Updated cluster defaults: {path}")

