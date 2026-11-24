from __future__ import annotations

from arena_simulation_setup.tree.World.Scenario import condition_sites, parse_scenario


def test_condition_sites_cover_ref_event_and_stop_conditions() -> None:
    scenario = parse_scenario(
        {
            "format": "arena-scenario/2",
            "robots": [
                {
                    "start": [0.0, 0.0, 0.0],
                    "phases": [
                        {
                            "goto": [4.0, 0.0, 0.0],
                            "until": "robot within 1.0 of 4.0,0.0",
                            "ref": {
                                "mobile": {"events": [{"when": "robot within 2.0 of 4.0,0.0", "do": [{"stop": {"until": "robot within 1.0 of 4.0,0.0"}}]}]},
                                "gripper": {"events": [{"when": "robot within 3.0 of 4.0,0.0", "do": [{"set": "close"}]}]},
                            },
                        }
                    ],
                }
            ],
        }
    )
    paths = [path for path, _node in condition_sites(scenario)]
    assert paths == [
        "robots[0].phases[0].until",
        "robots[0].phases[0].ref.mobile.events[0].when",
        "robots[0].phases[0].ref.mobile.events[0].do[0].until",
        "robots[0].phases[0].ref.gripper.events[0].when",
    ]


def test_condition_sites_name_the_index_of_listed_blocks() -> None:
    scenario = parse_scenario(
        {
            "format": "arena-scenario/2",
            "robots": [
                {
                    "start": [0.0, 0.0, 0.0],
                    "phases": [
                        {
                            "goto": [4.0, 0.0, 0.0],
                            "ref": {
                                "arm": [
                                    {"instance": "left", "events": [{"at": 1.0, "do": [{"go": 1.0}]}, {"when": "robot within 2.0 of 4.0,0.0", "do": [{"go": 1.0}]}]},
                                    {"instance": "right", "events": [{"at": 1.0, "do": [{"stop": {"until": "robot within 1.0 of 4.0,0.0"}}]}]},
                                ],
                                "lift": {"events": [{"when": "robot within 3.0 of 4.0,0.0", "do": [{"set": 0.2}]}]},
                            },
                        }
                    ],
                }
            ],
        }
    )
    paths = [path for path, _node in condition_sites(scenario)]
    assert paths == [
        "robots[0].phases[0].ref.arm[0].events[1].when",
        "robots[0].phases[0].ref.arm[1].events[0].do[0].until",
        "robots[0].phases[0].ref.lift.events[0].when",
    ]
