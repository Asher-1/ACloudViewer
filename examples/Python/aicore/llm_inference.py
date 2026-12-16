# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Text-only chat or multimodal chat with a separate projector; messages are (role, text) pairs."""

import json
import threading

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def chat(session, messages, images, **options):
    """Keep the session alive until each streaming worker has joined."""
    history = list(messages)
    while True:
        try:
            prompt = input('You> ').strip()
        except EOFError:
            return
        except KeyboardInterrupt:
            print()
            continue
        if prompt == '/quit':
            return
        if prompt == '/reset':
            history.clear()
            continue
        if not prompt:
            continue
        history.append(('user', prompt))
        completed, errors = [], []
        finished = threading.Event()

        def generate():
            try:
                completed.append(
                    session.generate(history,
                                     images=images,
                                     **options,
                                     stream_callback=lambda token: print(
                                         token, end='', flush=True)))
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        worker = threading.Thread(target=generate)
        worker.start()
        cancelled = False
        while True:
            try:
                if finished.wait(0.05):
                    break
            except KeyboardInterrupt:
                cancelled = True
                session.cancel()
        worker.join()
        print()
        if errors and not cancelled:
            raise errors[0]
        if cancelled:
            history.pop()
        elif completed:
            history.append(('assistant', completed[0].text))


def main(argv=None):
    parser = parser_for("llm", __doc__)
    parser.add_argument("--messages",
                        type=json.loads,
                        help='JSON role/text pairs, e.g. [["user","Hello"]]')
    parser.add_argument("--context-tokens", type=int, default=0)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stop-sequences", type=json.loads, default=[])
    parser.add_argument('--batch-tokens', type=int, default=0)
    parser.add_argument('--flash-attn',
                        type=int,
                        choices=(-1, 0, 1),
                        default=-1)
    parser.add_argument('--image-max-tokens', type=int, default=0)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "llm")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    projector_id = recipe["models"].get("mmproj_path")
    projector = cv.aicore.prepare_model(projector_id,
                                        args.data_root) if projector_id else ""
    images = [read_image(path) for path in paths]
    messages = args.messages if args.messages is not None else recipe["call"][
        "messages"]
    max_tokens = args.max_tokens if args.max_tokens is not None else recipe[
        "call"].get("max_tokens", 128)
    with cv.aicore.LlmSession(
            model_path,
            device=args.device,
            threads=args.threads,
            mmproj_path=projector,
            context_tokens=args.context_tokens,
            batch_tokens=args.batch_tokens,
            flash_attn=args.flash_attn,
            image_max_tokens=args.image_max_tokens) as session:
        if args.interactive:
            chat(session,
                 messages,
                 images,
                 max_tokens=max_tokens,
                 temperature=args.temperature,
                 top_p=args.top_p,
                 seed=args.seed,
                 stop_sequences=args.stop_sequences)
            return 0
        result = session.generate(
            messages,
            images=images,
            max_tokens=max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            stop_sequences=args.stop_sequences,
            stream_callback=(lambda token: print(token, end='', flush=True))
            if args.stream else None)
    print() if args.stream else print(result.text)
    show_result(args, recipe, result, paths, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
