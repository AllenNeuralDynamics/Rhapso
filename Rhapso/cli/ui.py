
"""Shared terminal presentation for the Rhapso CLI."""
import os
import shutil
import sys
import textwrap

def _width():
    return max(24, min(96, shutil.get_terminal_size((88, 24)).columns))

def _style(value, code):
    color = sys.stdout.isatty() and 'NO_COLOR' not in os.environ
    color = color and os.environ.get('TERM') != 'dumb'
    color = color and (
        os.name != 'nt'
        or bool(os.environ.get('WT_SESSION') or os.environ.get('ANSICON'))
    )
    return f'\033[{code}m{value}\033[0m' if color else str(value)

def note(value):
    for line in textwrap.wrap(
        str(value), max(16, _width() - 4), break_on_hyphens=False
    ):
        print('  ' + line)

def section(title, subtitle=None):
    print()
    print(_style(str(title).upper(), '1;93'))
    print(_style('-' * (_width() - 1), '2'))
    if subtitle:
        note(subtitle)

def option(key, label):
    prefix = f'  {str(key):>2}. '
    print(textwrap.fill(
        str(label), width=_width() - 1,
        initial_indent=prefix,
        subsequent_indent=' ' * len(prefix),
        break_on_hyphens=False,
    ))

def options(prompt, values):
    title = (
        'IMAGE FORMAT' if 'format' in prompt.lower() else
        'EXECUTION' if 'run on' in prompt.lower()
            or 'run split' in prompt.lower() else
        'EDIT SETTINGS' if 'section' in prompt.lower() else prompt
    )
    section('SETUP / ' + title)
    for key, value in values.items():
        option(key, value)

def catalog(pipelines, banner=None):
    if banner:
        logo = str(banner).strip("\n")
        if max(map(len, logo.splitlines()), default=0) > _width():
            logo = "\n".join(line[::2] for line in logo.splitlines())
        if max(map(len, logo.splitlines()), default=0) > _width():
            logo = "RHAPSO"
        try:
            logo.encode(sys.stdout.encoding or "utf-8")
        except UnicodeEncodeError:
            logo = logo.replace("█", "#")
        print()
        print(_style(logo, "1;93"))
    section("RHAPSO", "Image alignment and reconstruction")
    note("TIFF / Zarr  |  Enter q at any prompt to quit.")
    for number, (name, description) in enumerate(pipelines, 1):
        if number in (1, 8):
            section("COMPONENTS" if number == 1 else "WORKFLOWS")
        option(number, name)
        for line in textwrap.wrap(
            description, max(16, _width() - 7), break_on_hyphens=False
        ):
            print(_style("      " + line, "2"))

def prompt(label, default=None):
    suffix = f" [{default}]" if default is not None else ""
    lines = textwrap.wrap(
        str(label) + suffix, max(16, _width() - 4),
        break_on_hyphens=False,
    )
    return (
        "\n" + "\n".join("  " + line for line in lines)
        + "\n  " + _style(">", "1;93") + " "
    )

def _value(value):
    if value is None:
        return 'Not set'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    return {
        'local': 'Local machine', 'aws_cpu': 'AWS CPU cluster',
        'tiff': 'TIFF', 'zarr': 'Zarr',
    }.get(str(value), str(value))

def _table(values):
    labels = {
        'execution_backend': 'Execution',
        'input_type': 'Image format',
        'file_type': 'Image format',
        'run_generate_xml': 'Generate input XML',
        'defaults_preset': 'Defaults preset',
        'image_file_prefix': 'Input images',
        'xml_input_path': 'Input XML',
        'xml_file_path_detection': 'Input XML',
        'xml_output_file_path': 'Output XML',
        'n5_output_path': 'Output directory',
    }
    for key, value in values:
        label, text = labels.get(key, key), _value(value)
        size = min(34, max(16, _width() // 3))
        if len(label) <= size and len(text) <= _width() - size - 5:
            print(f'  {label:<{size}}  {text}')
        else:
            note(label + ':')
            for line in textwrap.wrap(
                text, max(16, _width() - 6), break_on_hyphens=False
            ):
                print('    ' + line)

def _settings(config):
    groups = {'Run': [], 'Locations': [], 'Parameters': [], 'AWS cluster': []}
    for key, value in config.items():
        if key.startswith('_') or key == 'pipeline':
            continue
        if key.startswith('aws_'):
            group = 'AWS cluster'
        elif key in {'execution_backend', 'input_type', 'file_type', 'defaults_preset', 'run_generate_xml'}:
            group = 'Run'
        elif any((word in key for word in ('path', 'prefix', 'directory'))) or key.endswith(('_root', '_dir', '_base')):
            group = 'Locations'
        else:
            group = 'Parameters'
        groups[group].append((key, value))
    for title, values in groups.items():
        if values:
            print('\n  ' + _style(title, '1;93'))
            _table(values)

def summary(config, title, steps=None):
    section('REVIEW / ' + title)
    _settings(config)
    for number, (kind, parameters) in enumerate(steps or (), 1):
        section(f'{number}. {kind.replace("_", " ").title()}')
        _settings(parameters)
    print()

def running(title):
    section('RUNNING / ' + title)
    sys.stdout.flush()

def complete(title):
    section('COMPLETE / ' + title)
    sys.stdout.flush()

def heading(title):
    print(_style(str(title), "1;93"))
