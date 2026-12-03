#!/bin/zsh
# screen.sh: held-out loss (10 JS files, 10 Python files, 1024 tokens each) for each edit.
# usage: screen.sh "TAG|edit args[|ENV=v ...]" ...   appends "TAG js_loss py_loss args" to $JSBENCH_DIR/screen.tsv
# Needs MODEL, GLMEDIT, JSBENCH_DIR (with corpus/js.screen.list and corpus/py.screen.list); COOL is
# an optional command run before each pass.
: ${MODEL:?set MODEL} ${GLMEDIT:?set GLMEDIT} ${JSBENCH_DIR:?set JSBENCH_DIR}
J=$JSBENCH_DIR
for spec in "$@"; do
  tag=${spec%%|*}; rest=${spec#*|}; args=${rest%%|*}; envs=""; [[ $rest == *"|"* ]] && envs=${rest#*|}
  grep -q "^$tag	" $J/screen.tsv 2>/dev/null && continue
  [ -n "$COOL" ] && eval $COOL
  js=$(env ${=envs} $GLMEDIT $MODEL ${=args} score $J/corpus/js.screen.list /dev/null 2>/dev/null)
  [ -n "$COOL" ] && eval $COOL
  py=$(env ${=envs} $GLMEDIT $MODEL ${=args} score $J/corpus/py.screen.list /dev/null 2>/dev/null)
  print -r -- "$tag	$js	$py	$args $envs" >> $J/screen.tsv
  print -r -- "$tag js $js py $py"
done
