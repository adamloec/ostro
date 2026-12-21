"""One errand run durably on Temporal three ways: by hand, by Ostro and by pydantic-ai.

The errand is as many lookups as the prompt says, one a reply, then an answer. The model is a
function that answers at once, so what a run takes is Temporal's work and the framework's. The
workflow written by hand is the floor: the same model and tool activities, with no framework.

Each way has a module of its own, since Temporal's sandbox imports a workflow's module again for
every run.
"""
