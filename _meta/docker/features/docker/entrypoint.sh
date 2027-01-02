#!/bin/bash

export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
command -v pyenv > /dev/null 2>&1 && eval "$(pyenv init - bash)"

first_boot(){
    set -e
    unset PYTHONPATH
    cd /opt/arena_ws
    source ./source
    _arena_venv_provision
    arena resource
    arena registry add docker
    echo "Running initial setup..."
    arena update || (( $? == 2 || $? == 3 ))
    rm -rf build/arena_assets install/arena_assets
    BUILD_ALL=1 arena build || true
    sudo touch /.built
    echo 'Initial setup complete.'
    echo -e '\033[0mRun \033[01;33marena feature docker commit\033[0m to save this state.'
}

if [ ! -f /.built ]; then
    exec 9> /tmp/arena-first-boot.lock
    if flock -n 9; then
        export -f first_boot
        PYTHONPATH=/opt/arena_ws/src/Arena/_meta python3 -m arena_cli.hostlog --run bash -c first_boot
    elif [ -t 0 ]; then
        echo "arena: initial setup running in another session, shell is ready (docker logs -f for progress)"
    else
        flock 9
    fi
    exec 9>&-
fi

exec "$@"
