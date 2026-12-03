#!/usr/bin/env bash
# Runs one command as a detached background job on the GPU machine (survives SSH disconnects).
#   bash job.sh NAME LOGDIR COMMAND [ARGS...]
# Writes LOGDIR/NAME.pid (job leader PID), LOGDIR/NAME.log (stdout+stderr) and, when the command ends,
# LOGDIR/NAME.exit (its exit code). Started by experiments/stage3_remote.py through:
#   nohup [setsid] bash job.sh ... > /dev/null 2>&1 < /dev/null &
name="$1"; logdir="$2"; shift 2
mkdir -p "$logdir"
rm -f "$logdir/$name.exit" "$logdir/$name.exit.tmp"
echo $$ > "$logdir/$name.pid"
"$@" > "$logdir/$name.log" 2>&1
code=$?
echo "$code" > "$logdir/$name.exit.tmp"
mv "$logdir/$name.exit.tmp" "$logdir/$name.exit"
exit "$code"
