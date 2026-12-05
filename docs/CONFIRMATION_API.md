# Confirmation request and response API

Available in the Sparkrun 0.4.4 alpha development branch. Plugins request explicit decisions without depending
on Click, terminal input, or an interactive UI framework.

```python
from sparkrun.plugins import ConfirmationRequest, request_confirmation

response = request_confirmation(
    ConfirmationRequest(
        source="example", kind="publisher_trust", title="Model publisher",
        message="Trust this publisher and fingerprint?",
        details=(("Publisher", "Example"), ("Fingerprint", fingerprint)),
    ),
    sctx=context.sctx,
)
if not response.accepted:
    raise RuntimeError("Publisher trust declined")
```

Requests contain immutable text fields, disclosure pairs, a boolean default,
a timeout and an opaque request ID. Responses contain the matching ID and a
boolean answer. A truthy string or mismatched response is invalid. Request and
response types are exported by `sparkrun.api` and `sparkrun.plugins`, with
`CONFIRMATION_API_VERSION = 1`.

Python clients bind a synchronous handler around the operation:

```python
from sparkrun import api
from sparkrun.api import ConfirmationResponse, confirmation_scope

def decide(request):
    return ConfirmationResponse(request.request_id, obtain_user_answer(request))

with confirmation_scope(decide, sctx=sctx):
    result = api.run(options, sctx=sctx)
```

Pass `sctx` to bind custom worker threads that do not copy Python context
variables. Complete background work before leaving the scope. Handlers must
return promptly on cancellation or deadline, and their exceptions propagate.
Cancellation/deadline checks after a handler returns prevent late approval from
being accepted. Absence of a handler raises `ConfirmationRequired`, which carries
the structured request; it never accepts the default automatically. No library
confirmation function prints or reads stdin.

## Interactive frontends

`ConfirmationBroker` bridges an operation thread to a UI. Bind it as the handler,
read `broker.pending()` from the UI thread and call
`broker.respond(request_id, accepted)` after the user acts. It supports several
pending requests, validates response IDs/types and rejects expired or duplicate
answers. Supply the frontend's cancellation event to the broker and close it
when the UI exits; waiting operations wake without granting approval.

The CLI installs a Click renderer at its frontend boundary. Noninteractive CLI
input cannot approve a request. A plugin-specific explicit approval option can
still bypass a prompt only according to that plugin's own authorization rules.
Recipe execution trust and publisher/license trust remain separate decisions.

## Daemon jobs

Daemon workers bind the API to their existing durable input protocol. A pending
job has state `waiting_input`; its prompt has the complete structured request
under `confirmation`, while retaining `prompt_id`, `kind`, `message`, `default`
and `deadline` for existing clients. Events and job snapshots expose the same
disclosure. The authenticated job input endpoint accepts:

```json
{"prompt_id": "the-request-id", "value": true}
```

Existing job ownership, scope, cancellation and duplicate-delivery rules apply.
Wrong types and stale answers are rejected. Expiry fails the confirmation even
if the request's displayed default was true. The response cannot grant a general
recipe trust override. Flare persists its verified publisher/key pair only after
its publisher confirmation returns an affirmative matching response.

Existing benchmark decision callbacks and unrelated CLI prompts retain their
existing contracts. They are not implicitly converted to publisher approvals.
