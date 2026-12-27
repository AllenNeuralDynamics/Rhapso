"""AWS sign-in checks and interactive recovery for Rhapso."""
from Rhapso.cli import ui as _ui

import os
import shutil
import subprocess


def needs_aws(config):
    return config.get("execution_backend") == "aws_cpu" or any(
        isinstance(value, str) and value.startswith("s3://")
        for value in config.values()
    )


def is_aws_auth_error(error):
    codes = {
        "AuthorizationHeaderMalformed", "ExpiredToken", "ExpiredTokenException",
        "InvalidClientTokenId", "InvalidAccessKeyId", "SignatureDoesNotMatch",
        "RequestExpired", "TokenRefreshRequired", "UnrecognizedClientException",
    }
    response = getattr(error, "response", {})
    code = response.get("Error", {}).get("Code")

    return code in codes or type(error).__name__ in {
        "NoCredentialsError", "PartialCredentialsError", "CredentialRetrievalError",
        "TokenRetrievalError", "UnauthorizedSSOTokenError", "SSOTokenLoadError",
    }


def _read_aws_export_block():
    import sys

    required = {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }

    def complete(data):
        try:
            values = _parse_aws_export_block(data.decode("utf-8"))
            return required.issubset(values)
        except (ValueError, UnicodeError):
            return False

    if not sys.stdin.isatty():
        data = bytearray()
        while True:
            line = sys.stdin.readline()
            if not line:
                return data.decode("utf-8")
            data.extend(line.encode("utf-8"))
            if complete(data):
                return data.decode("utf-8")

    import termios

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    settings = saved[:]
    settings[6] = saved[6][:]
    settings[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN)
    settings[6][termios.VMIN] = 1
    settings[6][termios.VTIME] = 0

    data = bytearray()
    termios.tcsetattr(fd, termios.TCSADRAIN, settings)

    try:
        sys.stdout.write("\x1b[?2004h")
        print("Paste all three export lines together.")
        print("The paste submits automatically; press Enter if it keeps waiting.")
        print("Values stay hidden. Ctrl+U clears the paste; Ctrl+C cancels.")
        print("Received 0 characters.", end="", flush=True)

        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError

            finished = False

            for byte in chunk:
                if byte == 4:
                    finished = True
                    break
                if byte == 21:
                    data.clear()
                elif byte in (8, 127):
                    if data:
                        data.pop()
                else:
                    data.append(byte)

            end = data.find(b"\x1b[201~")
            if end >= 0:
                del data[end:]
                finished = True

            print(
                f"\rReceived {len(data):,} characters. "
                "Waiting for the complete block or Enter.   ",
                end="",
                flush=True,
            )

            if finished or (
                data.endswith((b"\n", b"\r")) and complete(data)
            ):
                return data.decode("utf-8")

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        sys.stdout.write("\x1b[?2004l\n")
        sys.stdout.flush()


def _parse_aws_export_block(block):
    import shlex

    block = block.replace("\x1b[200~", "").replace("\x1b[201~", "")
    lexer = shlex.shlex(block, posix=True, punctuation_chars=";")
    lexer.whitespace_split = True

    allowed = {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
    values = {}

    for item in lexer:
        if item == "export" or (item and set(item) == {";"}):
            continue

        name, separator, value = item.partition("=")

        if not separator or name not in allowed or name in values:
            raise ValueError("Use only the AWS credential export assignments.")

        if any(character.isspace() for character in value):
            raise ValueError("A credential contains whitespace.")

        values[name] = value

    if not values.get("AWS_ACCESS_KEY_ID") or not values.get("AWS_SECRET_ACCESS_KEY"):
        raise ValueError("Include a nonempty access key and secret key.")

    return values


def set_aws_environment_credentials(config):
    print()

    while True:
        try:
            values = _parse_aws_export_block(_read_aws_export_block())
            break

        except KeyboardInterrupt:
            print("Credential entry cancelled. Your run settings are kept.")
            return False

        except (ValueError, UnicodeError):
            print("Could not read the exports. Paste only the credential block again.")

    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SECURITY_TOKEN"):
        os.environ.pop(name, None)

    config.pop("aws_profile", None)
    os.environ["AWS_ACCESS_KEY_ID"] = values["AWS_ACCESS_KEY_ID"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = values["AWS_SECRET_ACCESS_KEY"]

    token = values.get("AWS_SESSION_TOKEN", "")
    if token:
        os.environ["AWS_SESSION_TOKEN"] = token
    else:
        os.environ.pop("AWS_SESSION_TOKEN", None)

    print("AWS credential block loaded. Checking sign-in...")
    return True


def _verify_aws_session(session):
    from botocore.config import Config
    from botocore.exceptions import NoCredentialsError

    credentials = session.get_credentials()
    if credentials is None:
        raise NoCredentialsError()

    frozen = credentials.get_frozen_credentials()
    if (
        not (frozen.access_key or "").strip()
        or not (frozen.secret_key or "").strip()
    ):
        raise NoCredentialsError()

    session.client(
        "sts",
        region_name=session.region_name or "us-east-1",
        config=Config(
            connect_timeout=5,
            read_timeout=10,
            retries={"max_attempts": 1},
        ),
    ).get_caller_identity()


def _reuse_existing_aws_credentials(config):
    import json
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    profile = config.get("aws_profile")

    try:
        options = {"profile_name": profile} if profile else {}
        boto3.setup_default_session(**options)
        _verify_aws_session(boto3.DEFAULT_SESSION)
        return "existing credentials"

    except (BotoCoreError, ClientError) as original:
        if type(original).__name__ in {
            "EndpointConnectionError", "ConnectTimeoutError",
            "ReadTimeoutError", "ProxyConnectionError", "SSLError",
        }:
            raise

        executable = shutil.which("aws")
        if executable is None:
            raise

        try:
            command = [
                executable, "configure", "export-credentials",
                "--format", "process",
            ]
            if profile:
                command += ["--profile", profile]

            environment = dict(os.environ)
            environment["AWS_CLI_AUTO_PROMPT"] = "off"

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
                env=environment,
            )

            if result.returncode != 0:
                raise original

            payload = json.loads(result.stdout)
            keys = {
                "aws_access_key_id": payload["AccessKeyId"],
                "aws_secret_access_key": payload["SecretAccessKey"],
                "aws_session_token": payload.get("SessionToken"),
            }

            if not all(
                isinstance(keys[name], str) and keys[name].strip()
                for name in ("aws_access_key_id", "aws_secret_access_key")
            ):
                raise ValueError("Credentials were not available.")

            session = boto3.Session(**keys)
            _verify_aws_session(session)

        except (BotoCoreError, ClientError):
            raise
        except (
            OSError, ValueError, KeyError, TypeError,
            subprocess.SubprocessError,
        ):
            raise original from None

        # Share verified credentials with this process and its workers.
        os.environ["AWS_ACCESS_KEY_ID"] = keys["aws_access_key_id"]
        os.environ["AWS_SECRET_ACCESS_KEY"] = keys["aws_secret_access_key"]

        if keys["aws_session_token"]:
            os.environ["AWS_SESSION_TOKEN"] = keys["aws_session_token"]
        else:
            os.environ.pop("AWS_SESSION_TOKEN", None)

        os.environ.pop("AWS_SECURITY_TOKEN", None)

        if profile:
            os.environ["AWS_PROFILE"] = profile
            os.environ["AWS_DEFAULT_PROFILE"] = profile

        config.pop("aws_profile", None)
        boto3.DEFAULT_SESSION = session

        return "the existing AWS CLI sign-in"


def ensure_aws_authenticated(config, ask, show_help=False):
    if not needs_aws(config):
        return

    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

    profile = config.get("aws_profile")

    while True:
        if not show_help:
            try:
                source = _reuse_existing_aws_credentials(config)
                print(f"AWS access verified using {source}. Continuing.")
                return

            except ClientError as error:
                code = error.response.get("Error", {}).get("Code", "unknown")
                print(f"Current AWS credentials could not be verified ({code}).")

            except BotoCoreError as error:
                reason = type(error).__name__
                print(f"Current AWS access check failed ({reason}).")

                if reason in {
                    "EndpointConnectionError", "ConnectTimeoutError",
                    "ReadTimeoutError", "ProxyConnectionError", "SSLError",
                }:
                    print(
                        "Check the network or AWS endpoint; "
                        "your sign-in may still be valid."
                    )

        print()
        _ui.heading('AWS ACCESS CHECK — YOUR RUN SETTINGS ARE KEPT')
        print("  1. Sign in with AWS SSO if needed")
        print("  2. Use a configured AWS profile")
        print("  3. Paste AWS credential exports together")
        print("  r. Recheck current terminal credentials")
        print()
        print("For first-time SSO setup, run in another terminal:")
        print("  aws configure sso --profile YOUR_PROFILE")
        print()
        print("Retry reloads credential files. Exporting variables in another")
        print("terminal cannot change this running process; use option 3 for fresh values.")
        print()

        choice = ask("Choose 1, 2, 3, or r to retry", "r").lower()

        if choice == "r":
            show_help = False
            continue

        if choice == "3":
            if not set_aws_environment_credentials(config):
                show_help = True
                continue
            profile = None
            show_help = False
            continue

        if choice not in {"1", "2"}:
            print("Please choose 1, 2, 3, r, or q to quit.")
            show_help = True
            continue

        profile = ask(
            "AWS profile name",
            profile
            or os.environ.get("AWS_PROFILE")
            or os.environ.get("AWS_DEFAULT_PROFILE")
            or "default",
        )

        print(f"Using profile {profile} for this Rhapso process.")

        # Explicit profile selection replaces stale credential variables
        # only inside this process; the parent terminal is unchanged.
        for key in (
            "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN",
        ):
            os.environ.pop(key, None)

        os.environ["AWS_PROFILE"] = profile
        os.environ["AWS_DEFAULT_PROFILE"] = profile
        config["aws_profile"] = profile

        if choice == "1":
            executable = shutil.which("aws")

            if executable is None:
                print("AWS CLI is not available. Sign in externally, then retry.")
                show_help = True
                continue

            try:
                result = subprocess.run(
                    [executable, "sso", "login", "--profile", profile],
                    check=False,
                )
            except OSError:
                print("AWS CLI could not start. Sign in externally, then retry.")
                show_help = True
                continue

            if result.returncode != 0:
                print("SSO login did not finish successfully. Your settings are kept.")
                show_help = True
                continue

        show_help = False
