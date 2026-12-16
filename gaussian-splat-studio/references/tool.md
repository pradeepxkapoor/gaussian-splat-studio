# One prepared job through OpenCode or another MCP client

An application can expose one optional local tool to an agent. The operator prepares the job and chooses the destination. The model only calls `studio_run` with an empty argument object. Use this for a known job that the user has asked to run. Ordinary command-line use needs no server or language model.

## Set up

1. Finish [the local environment](workflow.md#setup). Install the vision models once if appropriate. Use a trusted job folder with one image, optional `request.txt` and optional `studio.json`. A job defaults to creating a movie.
2. Activate that same Python environment. From the installed skill folder, check the job and print the configuration. Replace the sample job path. Use the project working directory where the model cache is available or specify model directories in the environment.

```sh
python scripts/studio.py run jobs/first --dry-run
python adapters/prepared.py jobs/first --config --dry-run
```

3. For [OpenCode v2](https://opencode.ai/docs/mcp-servers/), merge the printed `mcp.servers.studio` entry into your project configuration. Keep existing unrelated servers and permissions. The fragment uses a direct tool with `codemode` disabled and the classic handshake. For another client, use the printed executable and argument list as a local stdio server.
4. Connect and check that the tool is listed. A dry run reports `checked` and `executed: false`. For a real job print the configuration again without `--dry-run`, update the entry and reconnect. Change the job by reconnecting with another folder. Disconnect the tool when finished.

## Give the model a short instruction

> Run my prepared Studio job. Call the studio_run tool now with {}. Use the tool receipt for the result.

For an application that gives a small model a single authorized job, an optional system message is included in [tool-prompt.txt](tool-prompt.txt). Keep the original request in the prepared file. Read the actual tool event, including its status, even if the model's closing sentence says something else.

## What the tool does

- [MCP](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) over [standard input and output](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports). It starts on demand. There is no network listener, automatic installation or background service.
- One server instance exposes one `run` action with empty arguments. The host supplies the folder at startup. Requests cannot choose another directory, change the instructions, supply shell commands or enable a model download. A second identical call returns the saved receipt.
- The tool verifies the original inputs before running and refuses a changed job. It uses the same CLI as `studio.py run`. Ordinary Studio project files and a short receipt are produced. A renderer can still write cache files under its configured work directory.
- A finished movie receipt includes `status` set to `done`, paths relative to the prepared folder, verified frame counts and the action IDs. A `review` result is returned as structured tool output so a client can display the choices. Stop here until the user or operator has resolved them. A `review` receipt can include a review ID and unresolved slot numbers with suggested `ID:motion` choices. The tool omits the instruction text. For `review` inspect the numbered sheet and [answer only the missing choices](workflow.md#answer-a-review). For `error` inspect the local CLI log. Silence, a skipped call and free-text claims are insufficient evidence.
- The client receives only metadata, selected actions and relative paths from this tool. A client with other tools enabled could access more data. Use a trusted job and scope client permissions to the authorized task. For the directory and protocol details see [prepared.py](../adapters/prepared.py).
