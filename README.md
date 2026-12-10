# Babble, Explore, Play: Self-Discovered Manipulation for Zero-Shot Transfer

A Franka Panda learns manipulation primitives from random probes, then composes them in scenes
with more bodies. Learning runs on a **floating hand** (the gripper without the arm), within the arm's
reachability map. **Spike-MPPI** ([paper](https://arxiv.org/abs/2609.28325) ·
[code](https://github.com/fleurssauvages/Spike-MPPI-Manipulation/tree/master)) is used only to execute
tasks, on the floating hand or on the full arm.

<p align="center">
  <a href="#learning-one-curiosity-driven-loop">Learning</a> ·
  <a href="#babble">Babble</a> ·
  <a href="#explore">Explore</a> ·
  <a href="#play">Play</a> ·
  <a href="#motor-control">Motor control</a> ·
  <a href="#run">Run</a> ·
  <a href="#layout">Layout</a> ·
  <a href="#install">Install</a> ·
  <a href="#related-work">Related work</a>
</p>

## Learning: one curiosity-driven loop

<p align="center">
  <img src="assets/readme/loop_architecture.png" alt="the developmental loop" width="900"><br>
  <sub><i>Figure 1. The developmental loop: curiosity hands the time of each epoch to the activities; between epochs,
  sleep dreams (replays the epoch's calls in simulation) and reorganises what they learned. Each block is named after the
  brain function it resembles; the names are analogies, not models of the brain.</i></sub>
</p>

Learning is a sequence of **epochs** (`python -m bep.learn`). Within an epoch, curiosity hands about 30 s of
wall time to babble, explore, play and imagine, block by block; between epochs, sleep dreams, then reorganises
what was learned. Each block is the counterpart of a mechanism of development or of the brain:

| Block | Biological analogue | Implementation |
|---|---|---|
| Curiosity | intrinsic motivation by learning progress | `bep/arbiter.py` |
| Babble | motor babbling | `bep/babble` |
| Explore | goal babbling | `bep/explore/explore.py` |
| Play | play as competence testing of chained calls | `bep/play/play.py` |
| Sleep | replay, refit, revise | `bep/learn.py` |
| Imagine | preplay, cerebellar internal model | `bep/brain/imagine.py`, `bep/brain/mind.py` |
| Dream | replay during sleep, counterfactuals, recombination | `bep/brain/mind.py` |
| Episodic memory | hippocampal index | `bep/babble/events.py`, `bep/explore/archive.py`, `bep/play/play.py` |
| Schemas | Piaget's schemas, accommodation | `bep/play/schemas.py`, `bep/brain/heuristic.py` |
| Cognitive map | build a predictive map | `bep/explore/qmap.py` |
| Prefrontal cortex (basal ganglia) | goal-directed vs habitual control | `bep/brain/brain.py` |
| Motor control | value, dopamine burst, withdrawal reflex | `bep/motor` |

### Curiosity

`bep/arbiter.py` · Every activity reports a competence after each of its blocks. The next block goes to the activity whose
competence changes fastest, i.e. it maximises learning progress. Babbling dominates while events are new; then the time
moves to exploring, playing and imagining.

<p align="center">
  <img src="assets/readme/epoch_budget.png" alt="wall time of three epochs, by activity" width="560"><br>
  <sub><i>Figure 2. Wall time of three epochs, by activity.</i></sub>
</p>

### Babble

`bep/babble` · Unscripted motor babbling: random hand moves and finger commands from random configurations, or
from rare states, states the schemas reached and scenes the dreams composed. An *event* is the change between two
settled states, keyed by discrete indicators.

<p align="center">
  <img src="assets/readme/babble.gif" alt="babble"><br>
  <sub><i>Figure 3. Motor babbling on the floating hand.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/probe_clusters.png" alt="the relations babbling found among the states its moves ended in" width="480"><br>
  <sub><i>Figure 4. The relations babbling found.</i></sub>
</p>

### Explore

`bep/explore` · For each schema, a Go-Explore graph grows in resumable blocks, in the full learning scene (the
schema's two bodies, the others as bystanders that keep their place). It grows from both ends:

- **backward** from the goal states: an earlier configuration is proposed from a solved node, placed by the Hand of
  God, and validated forward into the graph;
- **forward** from start states: the hand is placed near X as babble starts it, a few of babble's motor commands
  follow, and a settled state that holds the goal or lands on a solved node links the start into the graph.

A bandit weighs the two directions by their yield (new solved nodes per simulated second), so neither is chosen in
advance: backward suits a narrow goal (X on Y), forward a narrow start and a broad goal (X anywhere on the table, from
a stack). The table is a target too: the relation that puts X on Y is also explored with the table as Y, from stacks
the dreams composed, so taking X off a stack (by grasp or by push) is the same schema as putting it on. Calls that
failed in play become start states (first return, then explore). Each block logs, per pair of bodies, the backward
and forward hit rates and how far the starts lie from the graph.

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

`bep/play` · Chained calls of the schemas fit effect models (success, duration, relations made and broken).

<p align="center">
  <img src="assets/readme/play.gif" alt="play"><br>
  <sub><i>Figure 7. Play: chained calls of the schemas.</i></sub>
</p>

<p align="center">
  <img src="assets/readme/play_graph.png" alt="what play learned: the success rates of schema calls between relation states" width="480"><br>
  <sub><i>Figure 8. What play learned, as the abstract graph the brain plans on.</i></sub>
</p>

### Imagine

`bep/brain/imagine.py`, `bep/brain/mind.py` · In a scene composed from what exploration reached and what play
remembers (stacks and rows whose relations hold at rest), the goal whose imagined plan has a success probability
nearest 1/2 is planned, executed in simulation and compared with the imagination, to know which part should be
refined. Imagined calls are recorded apart from play's (`mind.jsonl`) and count half as much in every model fit.

### Dream

`bep/brain/mind.py` · At the start of sleep, the epoch's play calls are replayed from their recorded start states,
failures first: other calls from the same start (counterfactuals); a call that missed its goal but made another
relation counts as a success of the schema making that relation (hindsight); the relation instances of the
remembered states are recombined into new scenes (stacks the hand never built), kept for the next epochs' imagine,
explore and babble starts. The dreamed records join the models' fits at this sleep, at half weight. `--mind off`
learns without imagine's composed scenes and without dreams (the baseline).

### Sleep

`bep/learn.py` · Between epochs, the epoch is dreamed (above), every stored experience is replayed;
the cognitive map is refit; the schemas' preconditions are refit, and schemas split or merge.

### Episodic memory

`bep/babble/events.py`, `bep/explore/archive.py`, `bep/play/play.py` · Organizing what happened, as it happened. Exploration revisits the failures; sleep replays all of it. Mostly saving and keeping only the required archive to avoid memory expansion.

### Schemas

`bep/play/schemas.py`, `bep/brain/heuristic.py` · A schema is a relation the hand can make: its goal relation, its
preconditions, and how long it takes to make that relation from a given context, learned from play's
chains of calls.

<p align="center">
  <img src="assets/readme/heuristic.png" alt="the learned time still needed to make a on b from each relation state" width="560"><br>
  <sub><i>Figure 9. The time to go from one state to a goal state (here a on b), with the effect model's probability
  that the call making it succeeds from there (grey: no play examples behind the time).</i></sub>
</p>

### Cognitive map

`bep/explore/qmap.py` · One small quasimetric network learns how long it takes to go from any state to any other, based on every schema's graph. The result is a cost Φ.

<p align="center">
  <img src="assets/readme/cost_maps.png" alt="cost maps for grasping and placing, with and without an obstacle" width="480"><br>
  <sub><i>Figure 10. Vertical slices of the executor's cost (dark: low, white: high).</i></sub>
</p>

### Prefrontal cortex and basal ganglia

`bep/brain` · The goal is an example arrangement, read as required and forbidden relation instances: the example is
settled as given and jittered a little; what holds robustly is required, near misses are forbidden, the rest is free. The brain
searches the relation graphs the effect models predict, each call priced by its expected time with retries and guided by
the schemas' time to make each unmet goal literal, without simulating anything before acting (a call that fails is
learned from and the brain plans again), and takes decisions that keep succeeding as habits.

### Motor control

`bep/motor` · Spike-MPPI executes each call, on the full arm, with the cost Φ (value) + discrete
success reward (dopamine burst) + barrier (withdrawal reflex).

<p align="center">
  <img src="assets/readme/tower_robot.gif" alt="tower on the arm"><br>
  <sub><i>Figure 11. The learned schemas composed into a tower, executed on the full arm.</i></sub>
</p>

## Run

### Learn

```bash
python -m bep.learn --epochs 5
```

Learning runs in the scene `cubes4` (four cubes; the default `--scene`): babble, explore, play, imagine and dream all
work in the full scene. Learning saves its progress in `runs/seed<seed>/`, with a snapshot `epoch_<k>/` after every
epoch. Rerunning with a larger `--epochs` continues the run where it stopped.

- `--seed 7 --out runs/seed7` starts a separate run with seed `7` (default `0`).
- `--workers 4` limits learning to four worker processes (default: every core).
- `--mind off` learns without dreams and composed scenes (default `on`).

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
│   └── discovery.py        relations and schemas read from the events
│
├── explore/            reverse Go-Explore
│   ├── explore.py          growing each schema's graph from its goals and from its starts
│   ├── archive.py          the graph: validated states and edges
│   ├── field.py            Φ from the graph (nearest neighbours)
│   └── qmap.py             the cognitive map: Φ from a quasimetric network
│
├── play/               play
│   ├── play.py             chained calls and their records
│   ├── effect.py           what each call does: success, time, relations
│   └── schemas.py          preconditions, splits and merges
│
├── brain/              planning and tasks
│   ├── brain.py            search over predicted relation graphs, habits
│   ├── heuristic.py        learned cost of each unmet goal literal, from play's chains
│   ├── imagine.py          imagined goals, the event predictor
│   ├── mind.py             composed scenes, dreams, simulated calls
│   ├── tasks.py            tower, restack, arrange, example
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
first use), imageio + ffmpeg and Pillow for clips, an EGL or OSMesa GL for offscreen rendering.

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
