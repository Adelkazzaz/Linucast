# Distribution: .deb, GitHub Releases, and a signed APT repository

Everything here runs locally. Nothing in this document publishes anything by
itself.

## 1. Build the package

```sh
cd rust && cargo build --release -p linucast-engine && cd ..
./packaging/debian/build-deb.sh --engine rust/target/release/linucast-engine \
    --version 0.2.0 --arch amd64 --out dist/out
```

`dist/out/linucast_0.2.0_amd64.deb` contains:

| Path | Why |
|---|---|
| `/usr/bin/linucast-engine` | the binary |
| `/usr/share/man/man1/linucast-engine.1.gz` | `man linucast-engine` |
| `/usr/share/applications/linucast.desktop` | applications menu entry |
| `/usr/share/icons/hicolor/256x256/apps/linucast.png` | icon for the entry |
| `/usr/lib/udev/rules.d/60-linucast.rules` | gives `/dev/video10` to the `video` group |
| `/usr/share/doc/linucast/` | README, copyright, changelog |

The control file declares `Depends: libc6 (>= 2.28)` and
`Recommends: v4l2loopback-dkms`. The module is a Recommends, not a Depends,
because on Fedora it comes from RPM Fusion and on a Secure Boot machine it may
refuse to load unsigned; a package that hard-depends on it fails to install on
machines where the app would still run (preview only).

`postinst` tries `modprobe` and reloads udev, and never fails the install when
either does not work.

## 2. Release workflow

`.github/workflows/release.yml` runs on a `v*` tag:

1. builds the engine, runs the unit tests, refuses to publish if they fail
2. builds the `.deb` and a `SHA256SUMS`
3. attaches both to the GitHub Release for the tag
4. rebuilds the APT repository and publishes it to the `gh-pages` branch under
   `/apt`, keeping previously published versions in the pool

## 3. The APT repository

```sh
./packaging/apt/build-repo.sh --debs dist/out --out dist/apt --key <key-id>
```

It produces the standard layout:

```
public/
  linucast-archive-keyring.asc
  pool/main/*.deb
  dists/stable/InRelease          (clearsigned)
  dists/stable/Release.gpg        (detached)
  dists/stable/Release
  dists/stable/main/binary-amd64/Packages{,.gz}
```

### One-time key setup (do this once, on your machine)

```sh
gpg --quick-generate-key "Linucast Archive <contact.kazzaz@gmail.com>" rsa3072 sign 2y
gpg --list-secret-keys --with-colons | awk -F: '/^sec/{print $5; exit}'   # the key id
gpg --armor --export-secret-keys <key-id>                                 # into the GitHub secret
```

Then, in the repository settings:

- secret `APT_GPG_PRIVATE_KEY`: the exported private key
- variable `APT_GPG_KEY_ID`: the key id
- Pages: source = `gh-pages` branch, root

The private key never goes in the repository. Only the public key
(`linucast-archive-keyring.asc`) is published, and the workflow generates it from
the secret. Keep an offline copy of the private key: losing it means every user
has to re-add the repository under a new key.

### What the user does

```sh
curl -fsSL https://adelkazzaz.github.io/Linucast/apt/linucast-archive-keyring.asc \
  | sudo gpg --dearmor -o /usr/share/keyrings/linucast.gpg
echo "deb [signed-by=/usr/share/keyrings/linucast.gpg] https://adelkazzaz.github.io/Linucast/apt stable main" \
  | sudo tee /etc/apt/sources.list.d/linucast.list
sudo apt update && sudo apt install linucast
```

After that `sudo apt upgrade` picks up new versions, which is the whole point.

## 4. Verified locally, and what is not

Verified on 2026-12-22 with `dpkg-deb` and `gpg` on this machine:

- the `.deb` builds, its control file parses, and `dpkg-deb --contents` shows the
  expected layout with `root:root` ownership
- the repository metadata is generated with correct relative paths
- `InRelease` and `Release.gpg` both verify: "Good signature" from a throwaway
  key generated for the test only

Not verified: installing the `.deb` on a real system, `apt update` against the
published repository, arm64, and lintian cleanliness. Those need a machine with
root, which is the same machine the device test needs.
