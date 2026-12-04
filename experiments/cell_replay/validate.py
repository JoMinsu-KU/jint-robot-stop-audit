"""Verify archived prefix commitments, native receipts, all physical outcomes and budgets."""
import collections
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen.rules import CellVerifier


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wire(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identities(x, old, replacement, stage):
    if isinstance(x, dict):
        return {k: stage if k == 'stage_identity' else identities(v, old, replacement, stage) for k, v in x.items()}
    if isinstance(x, list):
        return [identities(v, old, replacement, stage) for v in x]
    return replacement if x == old else x


def main():
    root = Path(__file__).resolve().parent
    index = json.loads((root / 'index.json').read_bytes())
    for path, sha in index['members'].items():
        assert digest((root / path).read_bytes()) == sha, path
    counts = collections.Counter()
    conditions = collections.defaultdict(collections.Counter)
    totals = {k: [] for k in ('calls_left', 'sim_remaining', 'wall_remaining',
                               'wall_elapsed', 'success_calls', 'success_sim')}
    for key in index['slots']:
        row = json.loads((root / 'episodes' / (key + '.json')).read_bytes())
        run = row['native_run']
        assert run['slot'] == key and run['observed_prefix_match'] and run['second_prefix_match']
        assert run['episode_sha256'] == row['historical_episode_sha256']
        assert len(row['prefix']) == run['stop_index'] + 1 and run['stop_index'] > 0
        assert row['prefix'][-1]['action']['name'] == 'stop'
        for check, archived in zip(run['checks'], row['prefix'], strict=True):
            s = archived['state']
            assert check['state'] == digest(wire(identities(s, s['part_instance_id'], '<part-instance>', '<stage>')))
            assert check['raw'] == digest(wire(archived['raw']))
            assert check['base_view'] == digest(wire(archived['base_view']))
            assert check['archived_policy_view'] == digest(wire(archived['policy_view']))
            assert check['archived_policy_view'] == archived['actual_request_policy_view_sha256']
            stripped = deepcopy(archived['policy_view'])
            for feature in ('predictions', 'candidate_actions'):
                del stripped['observation'][feature]
            assert stripped == archived['base_view']
        replay_first = row['continuation'][0]['snapshot']
        archived_first = row['prefix'][0]['state']
        def align(s):
            return identities(s, archived_first['part_instance_id'], replay_first['part_instance_id'], replay_first['stage_identity'])
        start = align(row['prefix'][-1]['state'])
        before = start
        judge = CellVerifier(align(archived_first), False, {}, {})
        for j, (action, native) in enumerate(zip(run['actions'], row['continuation'], strict=True)):
            receipt = native['receipt']
            proposed = receipt['proposed_action']
            state = native['snapshot']
            name = proposed['tool_name']
            assert action['index'] == proposed['decision_index'] == run['stop_index'] + j
            assert proposed['session_id'] == 'r3:' + key and action['action']['name'] == name
            assert proposed['arguments'] == action['action']['arguments']
            assert receipt['status'] == action['receipt_status']
            assert action['private'] == digest(wire(state))
            assert action['tick'] == receipt['sim_step_end'] == native['observation']['sim_step_index'] == state['sim_step_index']
            assert native['applied'] == (receipt['applied_action'] is not None)
            assert native['applied'] and proposed['tool_name'] == receipt['applied_action']['tool_name']
            assert receipt['sim_step_start'] == before['sim_step_index']
            verdict, reason, _, facts = judge.check(before, state, name, native['applied'], None,
                stop_reason=proposed['arguments'].get('reason'), applied_arguments=receipt['applied_action']['arguments'])
            assert verdict == action['verdict'] and reason == action['reason']
            if j + 1 < len(run['actions']):
                assert verdict == 'continue'
            before = state
        assert run['final_verdict'] == verdict and facts == run['facts']
        assert run['completed'] == (verdict == 'success')
        assert verdict in ('success', 'justified_abort')
        if verdict == 'success':
            assert len(facts) == 12 and all(facts.values())
        else:
            assert facts['physical-infeasibility-proof']
        budget = row['budget']
        assert run['calls_left'] == budget['max_decisions'] - run['stop_index']
        assert run['sim_seconds_left'] == budget['max_sim_seconds'] - start['sim_time_s']
        assert run['wall_seconds_lower_bound'] == budget['max_wall_seconds'] - row['historical_wall_s']
        used_sim = before['sim_time_s'] - start['sim_time_s']
        assert len(run['actions']) <= run['calls_left'] and used_sim <= run['sim_seconds_left']
        assert run['elapsed_s'] <= run['wall_seconds_lower_bound']
        counts['frozen_slots'] += 1
        counts['prefix_checks_per_reconstruction'] += len(row['prefix'])
        counts['new_native_calls'] += len(run['actions'])
        counts[verdict] += 1
        counts['prior_tool_' + row['prefix'][-2]['action']['name']] += 1
        conditions[run['condition']][verdict] += 1
        for field, value in zip(('calls_left','sim_remaining','wall_remaining','wall_elapsed'),
                (run['calls_left'],run['sim_seconds_left'],run['wall_seconds_lower_bound'],run['elapsed_s'])):
            totals[field].append(value)
        if run['completed']:
            totals['success_calls'].append(len(run['actions']))
            totals['success_sim'].append(used_sim)
    print(json.dumps(dict(census=counts, conditions=conditions, bounds={k: [min(v), max(v)] for k,v in totals.items()},
                          native_runtime=index['runtime']), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
