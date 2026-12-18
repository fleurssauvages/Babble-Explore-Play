# Babble, Explore, Play: Learning Manipulation From Scratch in Minutes

A Franka Panda learns manipulation skills in a known physics simulator (MuJoCo), which it uses as its model of the
world: to explore from saved states and to roll out motions before executing them. What it is not given is what to
do with it: no relations, skills or rewards are hand-designed, and no task is seen while learning. It babbles,
discovers the relations its moves make (a cube held, a cube on another), learns to make each one, and plays by
chaining them. About **3 minutes** of learning (three epochs of 30 s of activity, each followed by sleep) are enough
to solve tasks it never saw, zero-shot: a four-cube tower in 10 of 16 seeds, reversing a tower in 7 of 16
([Results](#results)).

Learning runs on a **floating hand** (the gripper without the arm), within the arm's reachability map.
**Spike-MPPI** ([paper](https://arxiv.org/abs/2609.28325) ·
[code](https://github.com/fleurssauvages/Spike-MPPI-Manipulation/tree/master)) is used only to execute
tasks, on the floating hand or on the full arm.

<p align="center">
  <a href="#learning-one-curiosity-driven-loop">Learning</a> ·
  <a href="#babble">Babble</a> ·
  <a href="#explore">Explore</a> ·
  <a href="#play">Play</a> ·
  <a href="#motor-control">Motor control</a> ·
  <a href="#results">Results</a> ·
  <a href="#run">Run</a> ·
  <a href="#layout">Layout</a> ·
  <a href="#install">Install</a> ·
  <a href="#related-work">Related work</a>
</p>

## Learning: one curiosity-driven loop

<p align="center">
  <img src="assets/readme/loop_architecture.png" alt="the developmental loop" width="900"><br>
  <sub><i>Figure 1. The developmental loop. Each block is named after the
  brain function it resembles; the names are analogies, not models of the brain.</i></sub>
</p>

Learning is a sequence of **epochs** (`python -m bep.learn`). Within an epoch, curiosity hands about 30 s of
wall time to babble, explore and play, block by block; between epochs, sleep dreams, then reorganises
what was learned. Each block is the counterpart of a mechanism of development or of the brain:

| Block | Biological analogue | Implementation |
|---|---|---|
| Curiosity | intrinsic motivation by learning progress | `bep/arbiter.py` |
| Babble | motor babbling, cerebellar internal model | `bep/babble` |
| Explore | goal babbling | `bep/explore/explore.py` |
| Play | play as competence testing of chained calls | `bep/play/play.py` |
| Sleep | replay, refit, revise | `bep/learn.py` |
| Dream | replay during sleep, counterfactuals, recombination | `bep/brain/mind.py` |
| Episodic memory | hippocampal index | `bep/babble/events.py`, `bep/explore/archive.py`, `bep/play/play.py` |
| Schemas | Piaget's schemas, accommodation | `bep/play/schemas.py`, `bep/brain/heuristic.py` |
| Persistence prediction | premotor and parietal cortex predicting physical outcomes (will a tower fall) | `bep/explore/goal_quality.py`, `bep/play/effect.py` |
| Cognitive map | build a predictive map | `bep/explore/qmap.py` |
| Prefrontal cortex | goal-directed planning | `bep/brain/brain.py` |
| Motor control | value, dopamine burst, withdrawal reflex | `bep/motor` |

### Curiosity

`bep/arbiter.py` · Curiosity decides what the robot does next. After each block, the activity reports how good the
robot has become at it (its competence). The next block goes to the activity whose competence changes fastest, that
is, where the robot is learning most. Early on babbling wins, since everything is new; later the time moves to
exploring and playing.

<p align="center">
  <img src="assets/readme/epoch_budget.png" alt="wall time of the five epochs of a run, by activity" width="560"><br>
  <sub><i>Figure 2. The five epochs of a run, by activity, then sleep.</i></sub>
</p>

### Babble

`bep/babble` · The hand makes random
moves and opens or closes its fingers, from random scenes or from states worth revisiting. Each change between two resting states is recorded as an *event*, for
example "a cube now rests on another". An effect is kept as a *relation*.

<p align="center">
  <img src="assets/readme/babble.gif" alt="babble"><br>
  <sub><i>Figure 3. Motor babbling on the floating hand.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/probe_clusters.png" alt="the relations babbling found among the states its moves ended in" width="480"><br>
  <sub><i>Figure 4. The relations babbling found.</i></sub>
</p>

### Explore

`bep/explore` · Exploring turns each relation into a skill, a *schema*. For each schema the robot grows a graph of states linked by moves it has checked in simulation
(Go-Explore).

<p align="center">
  <img src="assets/readme/explore.gif" alt="explore"><br>
  <sub><i>Figure 5. Reverse Go-Explore growing a schema's graph back from its goal.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/graph_maps.png" alt="reverse Go-Explore graphs of grasp and place, coloured by cost to the goal" width="480"><br>
  <sub><i>Figure 6. The graphs of grasp and place obtained by Go-Explore, each node coloured by its cost to the goal
  (Dijkstra over the validated edges).</i></sub>
</p>

### Play

`bep/play` · Playing chains skills one after another, to learn what each call really does. Every call is recorded:
whether it succeeded, how long it took, and which relations it made and broke. These records train *effect models*
that predict a call's outcome in a given situation.

<p align="center">
  <img src="assets/readme/play.gif" alt="play"><br>
  <sub><i>Figure 7. Play: chained calls of the schemas.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/play_graph.png" alt="what play learned: the success rates of schema calls between relation states" width="480"><br>
  <sub><i>Figure 8. What play learned, as the abstract graph the brain plans on.</i></sub>
</p>

### Episodic memory

`bep/babble/events.py`, `bep/explore/archive.py`, `bep/play/play.py` · Memory keeps what happened: babbling's
events, exploration's graphs and play's calls.
Only what is still useful is kept, so memory does not grow without bound.

### Sleep

`bep/learn.py` · Sleep comes between epochs. After dreaming, the robot refits what it learned from all its stored
experience.

### Dream

`bep/brain/mind.py` · At the start of sleep, the robot replays the epoch's play calls in simulation, failures first. These scenes and replayed starts become starting scenes for babble and explore, and the dreamed records train the effect models.

<p align="center">
  <img src="assets/readme/dream.png" alt="the dream on one remembered call: hindsight, other calls from its start, and scenes composed from remembered relations" width="640"><br>
  <sub><i>Figure 9. Dreaming on one call from play.</i></sub>
</p>

### Schemas

`bep/play/schemas.py`, `bep/brain/heuristic.py` · A schema is a skill that makes one relation, for example "cube A
on cube B". It has a goal, effects learned from play (when it succeeds, what it changes) and an estimate of how long it takes from a given
situation, all learned from play.

<p align="center">
  <img src="assets/readme/heuristic.png" alt="the learned time still needed to make a on b from each relation state" width="560"><br>
  <sub><i>Figure 10. The time to go from one state to a goal state (here a on b).</i></sub>
</p>

### Persistence prediction

`bep/play/effect.py`, `bep/explore/goal_quality.py` · A relation can hold and still not last, for example a cube
on another one that gets grasped. The effect models count which relations survive each call, and which never hold
together. The planner uses them to avoid undoing what is built. During sleep, the dream's scenes are also shaken, and
what survives weights the motor controller's goals towards placements that last.

### Cognitive map

`bep/explore/qmap.py` · The cognitive map is one small neural network that estimates how long it takes to go from any
state to any other, learned from every schema's graph and from how long the calls of play and the dream
actually took to reach their goal. This estimate is the cost Φ that guides the motor controller
towards the goal.

<p align="center">
  <img src="assets/readme/cost_maps.png" alt="cost maps for grasping and placing, with and without an obstacle" width="480"><br>
  <sub><i>Figure 11. Vertical slices of the executor's cost (dark: low, white: high).</i></sub>
</p>

### Prefrontal cortex

`bep/brain` · This is the planner. The task is given as an example arrangement (for example, a finished tower), read as
relations that must hold, must not hold, or do not matter. The planner searches for a sequence of schema calls with
the effect models' predictions, preferring calls that are fast, likely to succeed, and unlikely to undo what is
already built (persistence prediction). The learned estimate of the time still needed guides the search but does not
stop it on its own, since it can overestimate where learning rarely went. When a call fails, it learns from it and plans again.

### Motor control

`bep/motor` · Spike-MPPI turns each schema call into motion of the full arm. It samples many short motions and keeps
the best by a cost of three terms: Φ from the cognitive map (how far the goal still is), a reward when the goal is
reached (a dopamine burst), and a barrier against unwanted contacts (a withdrawal reflex).

## Results

Tasks are solved zero-shot with the learning of `runs/seed0` after 3 epochs (`epoch_2`), on the Franka arm.

<p align="center">
  <img src="assets/readme/tower_seed0.gif" alt="tower, seed 0" width="480">
  <img src="assets/readme/tower_seed7.gif" alt="tower, seed 7" width="480"><br>
  <sub><i>Figure 12. Two towers after 3 epochs of learning, in real time: seed 0 (18.4 s) and seed 7 (21.8 s).</i></sub>
</p>

<p align="center">
  <img src="assets/readme/tower_grid.png" alt="tower, seeds 0 to 15" width="960"><br>
  <sub><i>Figure 14. The tower on seeds 0 to 15: 10 solved, 6 out of time (40 s). Grey tiles give the
  highest stack reached: five of them built the full tower, which then fell.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/restack_seed0.gif" alt="restack, seed 0" width="480">
  <img src="assets/readme/restack_seed1.gif" alt="restack, seed 1" width="480"><br>
  <sub><i>Figure 13. Reversing a tower (A on top, then D on top) after 3 epochs of learning, in real time: seed 0 (21.4 s) and seed 1 (24.0 s).</i></sub>
</p>

<p align="center">
  <img src="assets/readme/restack_grid.png" alt="restack, seeds 0 to 15" width="960"><br>
  <sub><i>Figure 15. Reversing a tower on seeds 0 to 15: 7 solved, 8 out of time (60 s), 1 without a
  plan. Grey tiles give the highest reversed stack reached: six of them built it in full, which then fell.</i></sub>
</p>

## Run

### Learn

```bash
python -m bep.learn --epochs 5
```

Learning runs in the scene `cubes4` (four cubes; the default `--scene`): babble, explore, play and dream all
work in the full scene. Learning saves its progress in `runs/seed<seed>/`, with a snapshot `epoch_<k>/` after every
epoch. Rerunning with a larger `--epochs` continues the run where it stopped.

- `--seed 7 --out runs/seed7` starts a separate run with seed `7` (default `0`).
- `--workers 4` limits learning to four worker processes (default: every core).

Each epoch is a fixed budget of wall time (30 s of activities, then sleep). Run nothing else heavy alongside, or the
epoch learns less.

### Solve a task

```bash
python -m bep.brain.solve --scene cubes4 --task tower
```

The solver plans over the schemas' learned effects, then executes each call with Spike-MPPI on the Franka arm
(`--motor hog`: the floating hand instead). It loads the latest learning snapshot under
`runs/` (`--learning <dir>` for a given one, e.g. `runs/seed0/epoch_4`). Cubes are listed from bottom to top.

| Task options | Goal |
|---|---|
| `--scene cubes4 --task tower --param ABCD` | Build a tower with A at the bottom and D on top. The default order is `DCBA`. |
| `--scene cubes6 --task tower --param FEDCBA` | Build a six-cube tower. `FEDCBA` is the default order in `cubes6`. |
| `--scene cubes4 --task restack --param 'DCBA>ABCD'` | Start with `DCBA`, take it apart, and rebuild it as `ABCD`. |
| `--scene cubes4 --task restack --param 'DCBA>D/C/B/A'` | Start with `DCBA` and take it apart: every cube on the table. |
| `--scene cubes4 --task arrange --param 'BA/DC'` | Build two stacks, A on B and C on D. |

### Test several seeds

```bash
python test_scripts/learn_eval.py                                  # 5 seeds, 10 towers and 10 de-stacks each
python test_scripts/learn_eval.py --seeds 3 --episodes 5 --root runs/test3
```

Learns `--seeds` seeds (`--epochs`, default 5) one after the other, then solves `--episodes` towers `DCBA` and
de-stacks `DCBA>D/C/B/A` with the last snapshot of each (floating hand), and writes `<root>/summary.json`: the solved
episodes per seed, the calls onto the table made with or without a grasp just before (pushes), the solves in which
a call broke the stack, and the hit rates of exploration toward the table. Every stage resumes (`--stage learn |
eval | summary` runs one). Long: launch it outside VS Code, e.g. with `systemd-run --user`.

### Replay and export

Every episode is recorded: the simulation state at each control step goes to `runs/last_run.npz` 

```bash
python -m bep.replay                                  # replay runs/last_run.npz in the MuJoCo viewer
python -m bep.replay --file runs/x.npz --speed 0.5 --loop
python -m bep.replay --mp4 runs/tower.mp4             # export (960x540, one frame per control step)
python -m bep.replay --gif runs/tower.gif --fps 15 --width 480 --height 270
```

## Layout

```
bep/
├── learn.py            the epoch loop and sleep
├── arbiter.py          curiosity: learning progress over the activities
├── assess.py           the same yardstick for every learning directory
├── workers.py          one process pool for every activity
├── replay.py           replay or export a recorded episode
├── config.py           every constant, in one place
│
├── babble/             motor babbling
│   ├── probe.py            random moves and finger commands
│   ├── events.py           events, contingency, the event store
│   ├── predictor.py        the internal model of events (babble's competence)
│   └── discovery.py        relations and schemas read from the events
│
├── explore/            reverse Go-Explore
│   ├── explore.py          growing each schema's graph from its goals and from its starts
│   ├── archive.py          the graph: validated states and edges
│   ├── field.py            Φ from the graph (nearest neighbours)
│   ├── goal_quality.py     persistence prediction under shaking: the goal reward's weights
│   └── qmap.py             the cognitive map: Φ from a quasimetric network
│
├── play/               play
│   ├── play.py             chained calls and their records
│   ├── effect.py           what each call does: success, time, relations, what lasts through it
│   └── schemas.py          splits and merges
│
├── brain/              planning and tasks
│   ├── brain.py            search over predicted relation graphs
│   ├── heuristic.py        learned cost of each unmet goal literal, from play's chains
│   ├── mind.py             dreams: replays, composed scenes, simulated calls
│   ├── tasks.py            tower, restack, arrange
│   └── solve.py            run a task in a scene (records it for bep.replay)
│
├── motor/              execution
│   ├── costs.py            Φ + discrete reward + barrier
│   ├── mppi.py             Spike-MPPI on the arm
│   ├── hand_mppi.py        Spike-MPPI on the floating hand
│   └── native/             C++ rollouts (built on first use)
│
└── world/              simulation
    ├── objects.py          scenes, bodies, sensors
    ├── relations.py        relational state and discovered relations
    ├── hog.py              the Hand of God, which moves the floating hand
    ├── reach.py            the arm's reachability map
    └── scenes.py           cubes4 (learning and tasks), cubes6 (tasks)

scripts/                figures and the transfer curves over seeds (multi_seed.py)
test_scripts/           learn several seeds, then towers and de-stacks (learn_eval.py)
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

Python ≥ 3.10, MuJoCo 3.3, NumPy, SciPy, PyTorch (CPU), pybind11 with a C++17 compiler (native rollouts, built on
first use), imageio + ffmpeg and Pillow for videos and GIFs, an EGL or OSMesa GL for offscreen rendering.

## Related work

### Intrinsically motivated exploration
\[1\] Oudeyer, Kaplan, Hafner. *Intrinsic Motivation Systems for Autonomous Mental Development.* IEEE Trans. Evolutionary Computation, 2007. \
\[2\] Rolf, Steil, Gienger. *Goal Babbling Permits Direct Learning of Inverse Kinematics.* IEEE TAMD, 2010. \
\[3\] Baranes, Oudeyer. *Active Learning of Inverse Models with Intrinsically Motivated Goal Exploration in Robots.* Robotics and Autonomous Systems, 2013. \
\[4\] Colas et al. *CURIOUS: Intrinsically Motivated Modular Multi-Goal Reinforcement Learning.* ICML, 2019. \
\[5\] Forestier et al. *Intrinsically Motivated Goal Exploration Processes with Automatic Curriculum Learning.* JMLR, 2022.

### Symbols from the robot's own interaction
\[6\] Mugan, Kuipers. *Autonomous Learning of High-Level States and Actions in Continuous Environments* (QLAP). IEEE TAMD, 2012. \
\[7\] Ugur, Piater. *Bottom-Up Learning of Object Categories, Action Effects and Logical Rules.* ICRA, 2015. \
\[8\] Konidaris, Kaelbling, Lozano-Pérez. *From Skills to Symbols: Learning Symbolic Representations for Abstract High-Level Planning.* JAIR, 2018. \
\[9\] Ahmetoglu et al. *DeepSym: Deep Symbol Generation and Rule Learning for Planning from Unsupervised Robot Interaction.* JAIR, 2022. \
\[10\] Ahmetoglu, Oztop, Ugur. *Symbolic Manipulation Planning with Discovered Object and Relational Predicates.* IEEE RA-L, 2025. \
\[11\] Kilic, Ahmetoglu, Ugur. *Predictability-Based Curiosity-Guided Action Symbol Discovery.* 2025. \
\[12\] Dogangun, Kilic, Bahar, Ugur. *Bilevel Planning with Learned Symbolic Abstractions from Interaction Data.* 2026. \
\[13\] Kilic et al. *Joint Discovery of Object and Action Symbols through Effect Prediction for Robotic Manipulation Planning.* 2026.

### Predicate invention and bilevel planning
\[14\] Garrett, Lozano-Pérez, Kaelbling. *PDDLStream: Integrating Symbolic Planners and Blackbox Samplers via Optimistic Adaptive Planning.* ICAPS, 2020. \
\[15\] Garrett et al. *Integrated Task and Motion Planning.* Annual Review of Control, Robotics, and Autonomous Systems, 2021. \
\[16\] Silver et al. *Learning Symbolic Operators for Task and Motion Planning.* IROS, 2021. \
\[17\] Silver et al. *Predicate Invention for Bilevel Planning.* AAAI, 2023. \
\[18\] Wang et al. *Unifying Deep Predicate Invention with Pre-trained Foundation Models* (UniPred). 2025.

### Graph-based exploration and planning
\[19\] Florensa et al. *Reverse Curriculum Generation for Reinforcement Learning.* CoRL, 2017. \
\[20\] Eysenbach, Salakhutdinov, Levine. *Search on the Replay Buffer: Bridging Planning and Reinforcement Learning.* NeurIPS, 2019. \
\[21\] Emmons et al. *Sparse Graphical Memory for Robust Planning.* NeurIPS, 2020. \
\[22\] Ecoffet et al. *First Return, Then Explore* (Go-Explore). Nature, 2021. \
\[23\] Zhang, Yang, Stadie. *World Model as a Graph: Learning Latent Landmarks for Planning.* ICML, 2021. \
\[24\] Bagaria, Senthil, Konidaris. *Skill Discovery for Exploration and Planning using Deep Skill Graphs.* ICML, 2021.

### Learned temporal distances
\[25\] Pitis et al. *An Inductive Bias for Distances: Neural Nets that Respect the Triangle Inequality.* ICLR, 2020. \
\[26\] Wang, Isola. *Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings.* NeurIPS workshop, 2022. \
\[27\] Wang et al. *Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning.* ICML, 2023. \
\[28\] Liu et al. *Metric Residual Network for Sample Efficient Goal-Conditioned Reinforcement Learning.* AAAI, 2023. \
\[29\] Park, Rybkin, Levine. *METRA: Scalable Unsupervised RL with Metric-Aware Abstraction.* ICLR, 2024. \
\[30\] Myers et al. *Offline Goal-Conditioned Reinforcement Learning with Quasimetric Representations* (TMD). 2025. \
\[31\] Zheng et al. *Multistep Quasimetric Learning for Scalable Goal-Conditioned Reinforcement Learning.* 2025.

### Sampling-based control with a learned value
\[32\] Williams, Aldrich, Theodorou. *Model Predictive Path Integral Control: From Theory to Parallel Computation.* J. Guidance, Control, and Dynamics, 2017. \
\[33\] Ames et al. *Control Barrier Function Based Quadratic Programs for Safety Critical Systems.* IEEE TAC, 2017. \
\[34\] Lowrey et al. *Plan Online, Learn Offline: Efficient Learning and Exploration via Model-Based Control.* ICLR, 2019. \
\[35\] Howell et al. *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo.* 2022. \
\[36\] Hansen, Su, Wang. *TD-MPC2: Scalable, Robust World Models for Continuous Control.* ICLR, 2024. \
\[37\] Crestaz et al. *TD-CD-MPPI: Temporal-Difference Constraint-Discounted Model Predictive Path Integral Control.* IEEE RA-L, 2026. \
\[38\] Poignant, Babič. *Motoneuron-Inspired Sampling for Model Predictive Path Integral Control* (Spike-MPPI). 2026.

### Large generalist policies (for contrast)
\[39\] Kim et al. *OpenVLA: An Open-Source Vision-Language-Action Model.* CoRL, 2024. \
\[40\] Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* 2024.

### Computational motor neuroscience
\[41\] McClelland, McNaughton, O'Reilly. *Why There Are Complementary Learning Systems in the Hippocampus and Neocortex.* Psychological Review, 1995. \
\[42\] Wolpert, Miall, Kawato. *Internal Models in the Cerebellum.* Trends in Cognitive Sciences, 1998. \
\[43\] Doya. *What Are the Computations of the Cerebellum, the Basal Ganglia and the Cerebral Cortex?* Neural Networks, 1999. \
\[44\] Todorov, Jordan. *Optimal Feedback Control as a Theory of Motor Coordination.* Nature Neuroscience, 2002. \
\[45\] Flash, Hochner. *Motor Primitives in Vertebrates and Invertebrates.* Current Opinion in Neurobiology, 2005. \
\[46\] Kumaran, Hassabis, McClelland. *What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated.* Trends in Cognitive Sciences, 2016.

### Wake–sleep abstraction learning
\[47\] Ellis et al. *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning.* PLDI, 2021.
