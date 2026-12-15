# The recorded Feuerzangenbowle demo in the cramera viewer, for BinderHub
# (https://binder.intel4coro.de). Only the viewer is installed: the scene is a finished
# recording, so neither CRAM nor ROS packages are needed. Jupyter's server proxy serves
# the viewer at /cramera/, which is also the page the server opens by default.
FROM intel4coro/jupyter-ros2:jazzy-py3.12

ARG CRAMERA_REPOSITORY=https://github.com/AICOR-Solutions/cramera.git
ARG CRAMERA_REF=a54e309c4a3029409d7efe6ae893e3860ac0ee57

USER root
RUN git init -q /opt/cramera \
    && cd /opt/cramera \
    && git fetch -q --depth 1 "${CRAMERA_REPOSITORY}" "${CRAMERA_REF}" \
    && git checkout -q FETCH_HEAD \
    # the Layers overlay starts folded on every screen here, so the recording shows alone
    && sed -i 's/setFolded(this.#elements.document.defaultView.matchMedia(NARROW_SCREEN).matches || this.#panelsNamed)/setFolded(true)/' \
        packages/viewer/src/cramera/web/app/application.js \
    && grep -q 'setFolded(true)' packages/viewer/src/cramera/web/app/application.js \
    # and plays at twice the speed until someone picks another in the speed menu
    && sed -i "s/this.#speed.value = '1';/this.#speed.value = '2';/" \
        packages/viewer/src/cramera/web/playback/timeline-view.js \
    && grep -q "this.#speed.value = '2';" packages/viewer/src/cramera/web/playback/timeline-view.js \
    && python3 -m pip install --no-cache-dir \
        /opt/cramera/packages/protocol /opt/cramera/packages/viewer \
        jupyter-server-proxy

# the recording's trajectory is kept gzipped in the repository (GitHub's 100 MB file limit)
COPY scenes /opt/festive/scenes
RUN gunzip /opt/festive/scenes/festive_punch/trajectory.json.gz
COPY binder/jupyter_server_proxy.json /opt/conda/etc/jupyter/jupyter_server_config.json

USER ${NB_USER}
WORKDIR ${HOME}
