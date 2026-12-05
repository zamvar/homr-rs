module.exports = {
  apps: [{
    name: 'cantica-homr',
    cwd: __dirname,
    script: 'service.mjs',
    exec_mode: 'fork',
    node_args: `--env-file=${__dirname}/.env`,
    instances: 1,
    autorestart: true,
    restart_delay: 5000,
    kill_timeout: 15000,
    watch: false,
    time: true,
  }],
};
