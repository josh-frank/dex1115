# dex1115
Collects yardstick catches from a meter stream and grows a random forest on them.
The meter only needs to serve server-sent events with JSON `{"g": conductance}` (see `--meter`).

On the Pi (standard library only), with the meter already serving:

    python3 train.py serve                  # then: ssh -L 8115:localhost:8115 pi@...
    python3 train.py serve --bind <pi-ip>   # or listen on one address (no password!)

Open http://localhost:8115/?who=nickname. Add `&mode=watch` for watch-only runs
(don't press during sticks) or `&mode=junk` to record deliberate artifacts.
After each round: W = read, C = not a read, both = not sure.

On the laptop:

    scp -r pi@...:dex1115/.data .
    pip install -r requirements.txt
    python3 train.py fit
