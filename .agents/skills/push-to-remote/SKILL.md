---
name: push-to-remote
description: Commit and push this blog to GitHub with the correct identity and sign-in, then confirm the deploy. Use when Steph asks to commit, push, publish or deploy, or when a push fails with "could not read Username".
---

# Commit and push

A push to `main` deploys the site. Commit only when Steph asks. Push only when Steph asks.

## 1. Commit

- The author is `Steph Huang <qinglinghuang0728@gmail.com>`. Add no co-author line and no "generated with" line.
- Run `git status` first. Stage the files of the task by name. Ask before you stage any other changed or untracked file.
- Write one line that says what the commit adds or changes.
- Run `git status` again after the commit.

## 2. Check before the push

```bash
git fetch origin && git rev-list --left-right --count main...origin/main
```

The result must be `N 0`: ahead by your commits, behind by none. If the branch is behind, stop and tell Steph.

## 3. Push

The remote is `https://github.com/cocolearnsthings/cocolearnsthings.github.io.git`. The repo config sends git to a credential file that is empty, so a plain `git push` fails with `could not read Username for 'https://github.com'`.

The `gh` tool is signed in to the `cocolearnsthings` account. Use that sign-in for the one command. Do not print the token, do not store it, and do not change the git config.

```bash
git -c credential.helper= -c 'credential.helper=!f() { test "$1" = get && echo username=cocolearnsthings && echo "password=$(/opt/homebrew/bin/gh auth token --user cocolearnsthings)"; }; f' push origin main
```

If `gh auth status` does not list `cocolearnsthings`, stop. Ask Steph to push from her terminal. Do not push with another account.

## 4. Confirm the deploy

Wait about one minute. Then check the workflow run and the live pages.

```bash
GH_TOKEN=$(/opt/homebrew/bin/gh auth token --user cocolearnsthings) /opt/homebrew/bin/gh run list --repo cocolearnsthings/cocolearnsthings.github.io --limit 1
```

```bash
/usr/bin/curl -s -o /dev/null -w '%{http_code}\n' https://cocolearnsthings.github.io/<path>/
```

Check each new page and each file that it loads. Tell Steph the commit hash, the result of the run, and what you did not check on the live site.
