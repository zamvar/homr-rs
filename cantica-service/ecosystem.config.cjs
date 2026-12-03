module.exports = {
  apps: [{
    name: 'cantica-homr',
    cwd: __dirname,
    script: 'service.mjs',
    node_args: '--env-file=.env',
    instances: 1,
    autorestart: true,
    restart_delay: 5000,
    kill_timeout: 15000,
    watch: false,
    time: true,
  }],
};
