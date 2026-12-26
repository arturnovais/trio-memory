from trio.agent import LLMAgent
from trio.bots import player_state
from trio.engine import Action

from .helpers import ScriptedModel, small_game


def _agent(condition: str, answers: list[str]):
    game = small_game()
    agent = LLMAgent(ScriptedModel(answers), condition)
    agent.reset(game, 0)
    return agent, player_state(game, 0)


def test_invalid_answer_is_retried_once():
    agent, state = _agent('full', ['{"reveal": "C99"}', '{"reveal": "C2", "why": "a 2"}'])
    assert agent.act(state) == Action.center(1)
    assert agent.n_invalid == 0
    assert len(agent.llm.prompts) == 2
    assert agent.llm.prompts[1][1].startswith(agent.llm.prompts[0][1])


def test_second_invalid_answer_counts_as_invalid():
    agent, state = _agent('full', ['no JSON here', '{"reveal": "C99"}'])
    assert agent.act(state) in state.legal
    assert agent.n_invalid == 1


def test_lookup_result_is_shown_in_the_next_prompt():
    agent, state = _agent('toolstate', ['{"tool": "lookup_number", "args": {"number": 2}}', '{"reveal": "C2"}'])
    assert agent.act(state) == Action.center(1)
    assert agent.tool_counts == {'lookup_number': 1}
    assert 'your lowest' in agent.llm.prompts[1][1]
