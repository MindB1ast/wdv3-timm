ARG PYTHON_BASE
FROM ${PYTHON_BASE}
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1
RUN --network=none --mount=type=bind,from=wheels,target=/wheels \
    python -c "import sys; assert sys.version_info[:2] == (3,12)" && \
    python -m pip install --no-cache-dir --no-index --only-binary=:all: --require-hashes \
    --find-links=/wheels -r /wheels/requirements.lock && python -m pip check
COPY __init__.py __main__.py contract.py journal.py app.py simulation.py /srv/wdv3_server/
COPY delivery.py manifest.py prepare.py receipts.py runtime.py uploads.py lifecycle.py /srv/wdv3_server/
# Context modes depend on the assembling umask (0600/0700 under 077)
# and COPY preserves them under root, which the runtime user could
# not read. Normalize the shipped tree for 10001:10001 without
# granting it write access: root-owned, dirs 0755, files 0644.
RUN --network=none \
    chmod 0755 /srv && \
    find /srv/wdv3_server -type d -exec chmod 0755 {} + && \
    find /srv/wdv3_server -type f -exec chmod 0644 {} + && \
    chown -R root:root /srv/wdv3_server
USER 10001:10001
# Runtime proof as the actual user, without launching the service:
# strict traversal of /srv must succeed (enumeration errors raise,
# never skip), every directory and regular file is readable to EOF
# and not writable, no symlinks/special files exist.
RUN --network=none HOME=/nonexistent-home python3 -c "import hashlib,os,stat; exec(chr(10).join(['import hashlib,os,stat','def _err(e):','    raise e','count=0','for dp,dn,fn in os.walk(\"/srv\",onerror=_err):','    st=os.lstat(dp)','    assert stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode), dp','    assert not os.access(dp,os.W_OK), dp','    for name in dn:','        p=os.path.join(dp,name)','        st=os.lstat(p)','        assert stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode), p','    for name in fn:','        p=os.path.join(dp,name)','        st=os.lstat(p)','        assert stat.S_ISREG(st.st_mode), p','        assert not os.access(p,os.W_OK), p','        with open(p,\"rb\") as _f: hashlib.file_digest(_f,\"sha256\")','        count+=1','assert count','import wdv3_server.__main__, wdv3_server.lifecycle']))"
ENTRYPOINT ["python", "-m", "wdv3_server"]
CMD ["prepare", "/run/secrets/pod.json", "/state/prepare/jobs.sqlite"]
