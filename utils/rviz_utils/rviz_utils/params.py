"""Node parameters of the rviz config generator."""

from __future__ import annotations

from arena_rclpy_mixins.params import Choices, Param

VIEW = Param[str]('view', 'map', 'Camera view of the generated config.', constraint=Choices('map', 'robot', 'robot3p'))
ROBOT = Param[int]('robot', 0, 'Index of the robot in the fleet that the robot views follow (negative counts from the end).')
VIEWPORT_RESOLUTION = Param[str]('viewport.resolution', '', 'Capture size of the viewport, WxH. Empty renders at the render panel size.')
ANON = Param[bool]('anon', False, 'Plain rviz without the Arena name, start picture and colors, for screenshots under double-blind review.')
THEME = Param[str]('theme', 'dark', 'Ground and window of the Arena look, without effect under anon.', constraint=Choices('dark', 'light'))
GENERATOR_PARAMS = (VIEW, ROBOT, VIEWPORT_RESOLUTION, ANON, THEME)
