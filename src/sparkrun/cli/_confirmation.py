"""Terminal renderer for public confirmation requests."""

import os
import sys
import time

import click

from sparkrun.confirmation import ConfirmationRequired, ConfirmationResponse, _ACTIVE_STATE


def confirm_request(request):
    if not sys.stdin.isatty():
        raise ConfirmationRequired(request)
    click.echo(request.title, err=True)
    for label, value in request.details:
        click.echo(f"{label}: {value}", err=True)
    deadline = time.monotonic() + request.timeout
    suffix = "[Y/n]" if request.default else "[y/N]"
    while True:
        click.echo(f"{request.message} {suffix}: ", nl=False, err=True)
        line = _read_answer(deadline)
        if line is None:
            return ConfirmationResponse(request.request_id, False)
        answer = line.strip().lower()
        if answer in {"y", "yes", "n", "no", ""}:
            accepted = request.default if not answer else answer in {"y", "yes"}
            return ConfirmationResponse(request.request_id, accepted)
        click.echo("Please answer yes or no.", err=True)


def _read_answer(deadline):
    """Poll terminal input so an operation cancellation or timeout can unwind."""
    line = ""
    while time.monotonic() < deadline:
        state = _ACTIVE_STATE.get()
        if state is not None:
            state.check()
        if os.name == "nt":
            import msvcrt

            if msvcrt.kbhit():
                character = msvcrt.getwch()
                if character == "\x03":
                    raise KeyboardInterrupt
                if character in {"\r", "\n"}:
                    click.echo(err=True)
                    return line
                if character == "\x08":
                    line = line[:-1]
                elif character.isprintable():
                    line += character
                    click.echo(character, nl=False, err=True)
            time.sleep(0.05)
        else:
            import select

            readable, _, _ = select.select([sys.stdin], [], [], min(0.1, max(0, deadline - time.monotonic())))
            if readable:
                answer = sys.stdin.readline()
                return answer if answer else None
    raise TimeoutError("Confirmation expired")
