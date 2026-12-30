# mujocoarm_VLA

Tested OpenVLA on a cube pickup task in MuJoCo. A pickup counts as a success when the arm lifts the cube **10 cm**.

The original purpose of this project was to test how well VLAs can zero-shot a pickup cube. Recent additions are for finetuning. 

As models continue to improve (i.e Agentic Robotics, PI1, GEN1), this repo could be used to baseline their zeroshot capabilities.

The best lift was **9.4 cm**. None of the 8 attempts reached the goal.

![The robot arm lifting the red cube](docs/pickup-episode-0040.gif)
