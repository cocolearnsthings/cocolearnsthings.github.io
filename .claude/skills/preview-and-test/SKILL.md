---
name: preview-and-test
description: Run a project's local dev or preview server, look at a page in the browser, take screenshots, test interactive behaviour at desktop and phone widths, and clean up afterwards. Use after every visual change, when you build or change a web page, and when the user asks whether the local site is up.
---

# Preview, test and clean up

A visual change is not finished until the user has seen it. Give the URL each time. Look at the page yourself before you ask the user to look.

## 1. Find how the project runs

Look in this order, and use the first that exists:

1. The project's instructions (`AGENTS.md`, `CLAUDE.md`, `README.md`).
2. `.claude/launch.json` (use it with `preview_start`).
3. The project's own scripts: `package.json` scripts, `Makefile`, `Procfile`, `docker-compose.yml`.
4. The usual command of the framework (`hugo server`, `npm run dev`, `python -m http.server`).

Note the port. If nothing tells you the command, ask.

## 2. Find or start the server

Check the port before you start a server. The user often has one running.

```bash
lsof -nP -iTCP:<port> -sTCP:LISTEN
```

- **A server is there:** use it. Do not stop it. It is not yours.
- **No server:** start one in the background. Remember that you started it.
- **"Address already in use":** another process has the port. Use that server if it is the same project. If not, start yours on a different port.

If the shell reports a common tool as "not found", the `PATH` is empty. Use the full path (`/usr/bin/curl`, `/usr/bin/git`, `/opt/homebrew/bin/<tool>`).

## 3. Check the build

If the project has a production build, run it into a scratch folder, not into the repo. Fix every error and warning. List the output to confirm that each new file is there. A dev server can serve a file that the production build leaves out.

## 4. Look at the page

- Open the local URL in the browser pane.
- **Cache:** the pane can show an old copy. After an edit, add `?v=2`, `?v=3` and so on to the URL. A console error marked "from an earlier page load" is from the old copy. Read the server's response with `curl` to see what it serves now.
- **Screenshots** need the pane on screen. If a screenshot times out, read the page with `read_page`, `get_page_text` or a JavaScript check, and tell the user that you took no screenshot.
- **Widths:** check desktop and the `mobile` preset (375 px). Confirm that `document.documentElement.scrollWidth` equals `window.innerWidth`. Set the viewport back to `desktop` when you finish.
- **States:** exercise the main action, then the empty, loading, error and stopped states.
- **Console:** read the errors after each run.
- **Iframes:** check the frame's `src`, its height after load, and one interaction inside `contentDocument`.

## 5. Test a page that calls a paid or real service

- Never type a real key, password or token into a page. Replace `window.fetch` in the page with a mock that returns the real response shape, and type a dummy value in the field.
- Make the mock behave like the real service where the behaviour matters to the page.
- Set long waits to a few seconds for the test.
- To learn what the real service does, call it from a script with a key from the place that the project's instructions name. Do not print the key. Keep the script in a scratch folder.
- Say which results came from the mock and which came from the real service.

## 6. Clean up

- Stop the server only if you started it. Find the process on the port and stop that process.
- Delete the scripts, builds and responses that you put in the scratch folder.
- Set the viewport back to `desktop`.
- Run `git status` and confirm that only the files of the task changed.

## 7. Report

Give the URL. Say what you checked, at which widths, and with a mock or the real service. Say what you did not check.
