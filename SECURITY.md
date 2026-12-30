# Security

Please don't open a public issue for security problems. Use "Report a vulnerability" under the repository's Security tab instead.

With `--allow-exec`, Hieros runs code written by a model. The subprocess limits are there to catch accidents, not attackers: that code can still read files and use the network. This is a known limitation, so run it inside a container or VM.
