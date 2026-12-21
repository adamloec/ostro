"""One errand run durably on Temporal: by hand, by Ostro and by pydantic-ai.

The errand is as many tool calls as the prompt says, one a reply, then an answer. Each agent
offers 40 tools and each call returns 4,000 characters, as an application's would. The model is a
function that answers at once, so what a run takes is Temporal's work and the framework's. The
workflow written by hand is the floor: the same model and tool activities, with no framework.
"""
