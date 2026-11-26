import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Initial Pedal Model Training

    This notebook is a first attempt at training a model of an effects pedal from the captures made with the training tool. Each capture pairs a dry input recording with the wet return from the pedal, along with the knob settings used for that take. We train a small convolutional network to predict the wet signal from the dry signal and the knob values, then listen to the result.

    The first cell imports everything we need. `get_device` comes from `mlutils` and picks CUDA, MPS or the CPU depending on what is available. `PedalUtils` isn't installed into the environment yet, so we add its `src` folder to `sys.path` before importing `PedalDataset` and `split_by_input` (this assumes marimo was started from the `model_train` folder).
    """)
    return


@app.cell
def _():
    import marimo as mo
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from pathlib import Path
    from mlutils import get_device
    import sys
    import matplotlib.pyplot as plt

    sys.path.append("PedalUtils/src")
    from pedalutils import PedalDataset, split_by_input

    return (
        DataLoader,
        Path,
        PedalDataset,
        Subset,
        get_device,
        mo,
        nn,
        plt,
        split_by_input,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plan

    1. set initial variables / params
    2. get device
    3. make test train data split from the dataset
    4. create data loaders for model
    5. build model
    6. train
    7. test
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training parameters

    All the values that control a run live in one cell so they are easy to change. `seed` is used everywhere randomness is involved (the split, the data loaders and the model weights) so a run can be repeated. `window_frames` is the length in samples of each training example. The `*_limit` values cap how many windows we use from each split, which keeps training quick whilst we are experimenting; increase them once the model looks sensible.
    """)
    return


@app.cell
def _(get_device):
    # Basic Global Variables for training

    device = get_device(show_info=True)
    seed = 12343
    window_frames = 2048
    batch_size = 32
    epochs = 10
    learning_rate = 0.01
    train_limit = 1024
    valid_limit = 256
    test_limit = 256
    return (
        batch_size,
        device,
        epochs,
        learning_rate,
        seed,
        test_limit,
        train_limit,
        valid_limit,
        window_frames,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and split the capture

    We need both the audio and the control knob settings to feed to the model, and all of this is read from the manifest. `PedalDataset` cuts each recording into windows of `window_frames` samples, so a single recording gives many examples. Each example is a tuple of `(input, target, controls)`, where the audio is shaped `(channels, frames)` and the controls are a 1D tensor of knob values.

    `split_by_input` groups the windows by dry input file before splitting, so every window from a given input ends up in the same subset. If we split the windows at random the model would see the same input audio in training and testing, and the test score would look better than it really is.
    """)
    return


@app.cell
def _(Path, PedalDataset, seed, split_by_input, window_frames):
    manifest_location = Path(
        "/Users/jmacey/teaching/SEM/SEMAssignment26-27Jon/output_data/OMG_Capture/manifest.json"
    )

    dataset = PedalDataset(manifest_location, window_frames=window_frames)
    train_split, valid_split, test_split = split_by_input(dataset, seed=seed)

    print(
        f"Sample Rate : {dataset.sample_rate} Hz, controls {dataset.control_labels}"
    )
    print(len(train_split), len(valid_split), len(test_split))
    return dataset, manifest_location, test_split, train_split, valid_split


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data loaders

    The full splits contain more windows than we need for a quick experiment, so `partition` picks a random, seeded subset of each one up to the limits set above. Only the training loader shuffles; the validation and test loaders keep a fixed order, so their scores are comparable between epochs and runs.
    """)
    return


@app.cell
def _(
    DataLoader,
    Subset,
    batch_size,
    seed,
    test_limit,
    test_split,
    torch,
    train_limit,
    train_split,
    valid_limit,
    valid_split,
):
    def partition(split: Subset, limit: int) -> Subset:
        indices = torch.randperm(
            len(split), generator=torch.Generator().manual_seed(seed)
        )[:limit]
        return Subset(split, indices=indices.tolist())

    train_loader = DataLoader(
        partition(train_split, train_limit),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    valid_loader = DataLoader(
        partition(valid_split, valid_limit), batch_size=batch_size
    )
    test_loader = DataLoader(
        partition(test_split, test_limit), batch_size=batch_size
    )

    print(
        f"Windows {len(train_loader.dataset)} train, {len(valid_loader.dataset)} validation, {len(test_loader.dataset)} test"
    )
    return test_loader, train_loader, valid_loader


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Create a model and loss

    The data arrives in the shape `(batch, channels, frames)`. The control knobs don't change over a window, so in `forward` we repeat each knob value along the time axis and add them as extra input channels. The network can then see the knob settings at every sample.

    The model itself is two 1D convolutions. The first has a kernel of `history_frames + 1` samples, so each output sample is calculated from the current input sample and the `history_frames` samples before it, which gives the model a short memory similar to the filters inside a pedal. We pad only on the left so the model never looks at future samples. `Tanh` adds the non-linearity needed for distortion style effects, and the final `1x1` convolution mixes the 16 features back down to a single output channel.
    """)
    return


@app.cell
def _(dataset, device, nn, seed, torch):
    class PedalModel(nn.Module):
        def __init__(self, input_channels: int, num_controls: int) -> None:
            super().__init__()
            self.history_frames = 32
            self.layers = nn.Sequential(
                nn.Conv1d(
                    input_channels + num_controls,
                    16,
                    kernel_size=self.history_frames + 1,
                ),
                nn.Tanh(),
                nn.Conv1d(16, 1, kernel_size=1),
            )

        def forward(
            self, inputs: torch.Tensor, controls: torch.Tensor
        ) -> torch.Tensor:
            knob_channels = controls.unsqueeze(-1).expand(
                -1, -1, inputs.shape[-1]
            )
            features = torch.cat((inputs, knob_channels), dim=1)
            features = nn.functional.pad(features, (self.history_frames, 0))
            return self.layers(features)

    torch.manual_seed(seed)
    model = PedalModel(dataset.input_channels, len(dataset.control_labels)).to(
        device
    )
    return (model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The loss is the mean squared error between the prediction and the recorded pedal output. We skip the first `history_frames` samples of each window because those outputs were calculated from the zero padding rather than real audio. Adam is used as the optimiser with the learning rate set above.
    """)
    return


@app.cell
def _(learning_rate, model, nn, torch):
    def audio_loss(
        predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        return nn.functional.mse_loss(
            predictions[..., model.history_frames :],
            targets[..., model.history_frames :],
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    return audio_loss, optimizer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train

    Each epoch makes one pass over the training loader, updating the weights after each batch, then measures the loss on the validation loader with gradients turned off. The loss for each batch is weighted by the batch size so the last, possibly smaller, batch doesn't skew the average. The per epoch losses are kept in `train_losses` and `valid_losses` for plotting.

    Note that this cell owns the training, so changing anything it depends on (the parameters, the model or the loaders) will run training again.
    """)
    return


@app.cell
def _(
    audio_loss,
    device,
    epochs,
    model,
    optimizer,
    torch,
    train_loader,
    valid_loader,
):
    train_losses = []
    valid_losses = []
    for _epoch in range(epochs):
        model.train()
        _total = 0.0
        for _inputs, _targets, _controls in train_loader:
            _inputs = _inputs.to(device)
            _targets = _targets.to(device)
            _controls = _controls.to(device)
            optimizer.zero_grad()
            _loss = audio_loss(model(_inputs, _controls), _targets)
            _loss.backward()
            optimizer.step()
            _total += _loss.item() * len(_inputs)
        train_losses.append(_total / len(train_loader.dataset))
        # eval step
        model.eval()
        _total = 0.0
        with torch.no_grad():
            for _inputs, _targets, _controls in valid_loader:
                _inputs = _inputs.to(device)
                _targets = _targets.to(device)
                _controls = _controls.to(device)
                _total += audio_loss(
                    model(_inputs, _controls), _targets
                ).item() * len(_inputs)
            valid_losses.append(_total / len(valid_loader.dataset))
        print(
            f"Epoch {_epoch} train MSE {train_losses[-1]:.4f}  Validation MSE {valid_losses[-1]:.4f}"
        )

    trained_model = model
    return train_losses, trained_model, valid_losses


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plotting both losses lets us see whether the model is still improving and whether it is starting to overfit. If the validation loss rises whilst the training loss keeps falling, the model is learning the training windows rather than the pedal.
    """)
    return


@app.cell
def _(plt, train_losses, valid_losses):
    _fig, _ax = plt.subplots(layout="constrained")
    _ax.plot(range(1, len(train_losses) + 1), train_losses, label="Training")
    _ax.plot(range(1, len(valid_losses) + 1), valid_losses, label="Validation")
    _ax.set(xlabel="Epoch", ylabel="Mean Squared Error")
    _ax.legend()
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Test

    Finally we measure the loss on the held out test split. None of these dry inputs were used for training or validation, so this is the best indication of how well the model works on audio it hasn't seen.
    """)
    return


@app.cell
def _(audio_loss, device, test_loader, torch, trained_model):
    trained_model.eval()
    _total = 0.0
    with torch.no_grad():
        for _inputs, _targets, _controls in test_loader:
            _inputs = _inputs.to(device)
            _targets = _targets.to(device)
            _controls = _controls.to(device)
            _total += audio_loss(
                trained_model(_inputs, _controls), _targets
            ).item() * len(_inputs)
            inputs, targets, controls = next(iter(test_loader))
            prediction = trained_model(
                inputs.to(device), controls.to(device)
            ).cpu()
        test_loss = _total / len(test_loader.dataset)
    print(f"Held out mse {test_loss:.6f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Listen to the results

    A low MSE doesn't tell us whether the model sounds like the pedal, so we also listen to it. Here we build a second dataset without `window_frames`, so each example is a whole recording rather than a short window. Using the same seed with `split_by_input` gives the same test inputs as above, so everything we listen to is unseen by the model.

    Move the slider to choose a test recording. The cell after it runs the model over the whole recording, which works because the convolutions don't depend on a fixed input length.
    """)
    return


@app.cell
def _(PedalDataset, manifest_location, seed, split_by_input):
    playback_dataset = PedalDataset(manifest_location)
    _, _, playback_samples = split_by_input(playback_dataset, seed=seed)
    return playback_dataset, playback_samples


@app.cell
def _(mo, playback_samples):
    playback_sample = mo.ui.slider(
        start=0,
        stop=len(playback_samples) - 1,
        value=0,
        step=1,
        show_value=True,
        debounce=True,
        label="Test sample",
    )
    playback_sample
    return (playback_sample,)


@app.cell
def _(device, playback_sample, playback_samples, torch, trained_model):
    playback_input, playback_target, playback_controls = playback_samples[
        playback_sample.value
    ]
    trained_model.eval()
    with torch.no_grad():
        playback_prediction = trained_model(
            playback_input[None].to(device), playback_controls[None].to(device)
        )[0].cpu()
    return (
        playback_controls,
        playback_input,
        playback_prediction,
        playback_target,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The three signals are scaled by the same gain so their relative levels are preserved. The gain only ever turns the audio down, to stop anything over full scale from clipping, and `normalize=False` stops the player from rescaling each clip on its own.
    """)
    return


@app.cell
def _(
    mo,
    playback_controls,
    playback_dataset,
    playback_input,
    playback_prediction,
    playback_target,
):
    _signals = {
        "Dry signal": playback_input,
        "Recorded pedal return": playback_target,
        "Model prediction": playback_prediction,
    }
    _peak = max(signal.abs().max().item() for signal in _signals.values())
    _gain = 1.0 / max(1.0, _peak)
    _settings = ", ".join(
        f"{label}: {value:.0%}"
        for label, value in zip(
            playback_dataset.control_labels, playback_controls.tolist()
        )
    )
    mo.vstack(
        [
            mo.md(f"Knob settings: {_settings}"),
            *[
                mo.vstack(
                    [
                        mo.md(f"**{label}**"),
                        mo.audio(
                            src=(signal * _gain).detach().cpu().numpy(),
                            rate=playback_dataset.sample_rate,
                            normalize=False,
                        ),
                    ]
                )
                for label, signal in _signals.items()
            ],
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Play through the model

    The playback section above only lets us hear the knob settings that were recorded. Here we can choose any knob positions and hear what the trained model predicts. We can either pick a dry clip from the validation split or upload our own dry WAV, then set the knobs and listen to the input and output side by side. The waveform plots underneath show the whole clip and a short excerpt so we can see what the model has done to the signal.

    The capture only contains the 0%, 50% and 100% knob positions, so anything in between is the model's prediction for a setting we never recorded. This is a good way of checking whether it has learnt something sensible about the pedal or has just memorised the three positions.
    """)
    return


@app.cell
def _():
    # extra imports for this section, kept separate so adding them doesn't re-run training
    from io import BytesIO
    import soundfile as sf
    from wigglystuff import Knob

    return BytesIO, Knob, sf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We take the validation split of the full length `playback_dataset`. Using the same seed gives the same split as before, so none of these clips were used for training.
    """)
    return


@app.cell
def _(playback_dataset, seed, split_by_input):
    _, audition_clips, _ = split_by_input(playback_dataset, seed=seed)
    return (audition_clips,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `audio_players` is a small helper that lays out an audio player for each signal. As in the playback section, every signal shares one gain so we can compare their levels. The gain only turns the audio down, and we also clamp to the range -1 to 1 because the model output isn't bounded and could otherwise clip in the browser.
    """)
    return


@app.cell
def _(mo, torch):
    def audio_players(
        signals: dict[str, torch.Tensor], sample_rate: int
    ) -> mo.Html:
        """
        Lay out an audio player for each signal using a shared gain.

        Parameters
        ----------
            signals : dict[str, torch.Tensor]
                label and (channels, frames) audio for each player
            sample_rate : int
                sample rate of all the signals in Hz

        Returns
        -------
            mo.Html
                the players stacked horizontally
        """
        gain = 1 / max(
            1.0, max(audio.abs().max().item() for audio in signals.values())
        )
        return mo.hstack(
            [
                mo.vstack(
                    [
                        mo.md(f"**{label}**"),
                        mo.audio(
                            (audio.detach().cpu().double() * gain)
                            .clamp(-1, 1)
                            .numpy(),
                            rate=sample_rate,
                            normalize=False,
                        ),
                    ]
                )
                for label, audio in signals.items()
            ],
            wrap=True,
        )

    return (audio_players,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Controls

    We create one `Knob` from [wigglystuff](https://github.com/koaning/wigglystuff) for each control in the manifest. Each knob is wrapped in `mo.ui.anywidget` so marimo re-runs the cells that depend on it when it changes. The knobs are also unpacked into their own names, because marimo only tracks UI elements that are bound to a global variable. The knobs run from 0 to 100% and default to 50%.

    Use the number box to choose a validation clip, or upload a WAV to use that instead. Clear the upload to go back to the validation clips.
    """)
    return


@app.cell
def _(Knob, audition_clips, dataset, mo):
    audition_sample = mo.ui.number(
        start=1,
        stop=len(audition_clips),
        step=1,
        value=1,
        debounce=True,
        label="Dry validation sample",
    )
    audition_upload = mo.ui.file(
        filetypes=[".wav"],
        max_size=10_000_000,
        label="Or upload a dry WAV",
    )
    audition_knobs = [
        mo.ui.anywidget(
            Knob(
                min_value=0,
                max_value=100,
                value=50,
                ticks=3,
                label=f"{label} (%)",
                color="tomato",
            )
        )
        for label in dataset.control_labels
    ]
    # the order matches dataset.control_labels, which is the order the model expects
    audition_level, audition_tone, audition_drive = audition_knobs
    mo.vstack(
        [
            mo.hstack(
                [audition_sample, audition_upload], justify="start", wrap=True
            ),
            mo.md(
                "Upload a mono or stereo WAV (up to 10 MB). We keep its original sample rate "
                "for prediction, playback and plots, and mix stereo to mono for this model. "
                "Clear the upload to return to the validation sample."
            ),
            mo.hstack(audition_knobs, justify="start", wrap=True),
        ]
    )
    return (
        audition_drive,
        audition_level,
        audition_sample,
        audition_tone,
        audition_upload,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choose the input

    This cell works out which audio to feed to the model. If a file has been uploaded we read it from memory with `soundfile` and transpose it to the `(channels, frames)` layout the model uses. The model was trained on mono audio, so a stereo file is mixed down by averaging the channels (or a mono file is copied across channels if the model ever expects more than one).

    `mo.stop` halts the cell with a message rather than raising an error, which covers an empty file, a file `soundfile` can't read or audio containing `NaN` or infinite values. Nothing downstream runs until the input is valid.

    Note that an uploaded file keeps its own sample rate. The model doesn't know about sample rates, so a file recorded at a rate other than the capture's 44.1 kHz will still play correctly, but the `history_frames` sample history covers a different length of time and the result may not match the real pedal.
    """)
    return


@app.cell
def _(
    BytesIO,
    audition_clips,
    audition_sample,
    audition_upload,
    dataset,
    mo,
    sf,
    torch,
):
    _files = audition_upload.value
    if _files:
        _file = _files[0]
        try:
            with sf.SoundFile(BytesIO(_file.contents)) as _wav:
                _source_rate = _wav.samplerate
                mo.stop(_wav.frames < 1, mo.md("Choose a non-empty WAV."))
                audition_input = torch.from_numpy(
                    _wav.read(dtype="float32", always_2d=True).T.copy()
                )
        except sf.LibsndfileError:
            mo.stop(
                True,
                mo.md(
                    "Could not read the uploaded audio. Choose a valid WAV."
                ),
            )
        mo.stop(
            not torch.isfinite(audition_input).all().item(),
            mo.md("Choose a clip with finite audio samples."),
        )
        _source_channels = audition_input.shape[0]
        if dataset.input_channels == 1:
            audition_input = audition_input.mean(dim=0, keepdim=True)
        elif _source_channels == 1:
            audition_input = audition_input.expand(
                dataset.input_channels, -1
            ).clone()
        mo.stop(
            audition_input.shape[0] != dataset.input_channels,
            mo.md(
                f"Choose mono audio or a WAV with {dataset.input_channels} channels."
            ),
        )
        audition_rate = _source_rate
        audition_name = f"{_file.name} ({audition_rate:,} Hz, {_source_channels} channel(s))"
    else:
        mo.stop(
            audition_sample.value is None, mo.md("Choose a validation sample.")
        )
        _index = int(audition_sample.value)
        # the number box counts from 1 but the subset is indexed from 0
        audition_input, _, _controls = audition_clips[_index - 1]
        audition_name = f"Validation sample {_index}"
        audition_rate = dataset.sample_rate
    mo.stop(
        not torch.isfinite(audition_input).all().item(),
        mo.md("Choose a clip with finite audio samples."),
    )
    return audition_input, audition_name, audition_rate


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Run the model

    The knob values are read from each widget (an anywidget's `value` is a dictionary of its synced traits) and divided by 100 to give the 0 to 1 range the model was trained with. We add a batch dimension with `unsqueeze(0)`, run the model with gradients off and take the single result back off the batch with `[0]`. As in the playback section the whole clip goes through in one pass.
    """)
    return


@app.cell
def _(
    audio_players,
    audition_drive,
    audition_input,
    audition_level,
    audition_name,
    audition_rate,
    audition_tone,
    device,
    mo,
    torch,
    trained_model,
):
    _controls = (
        torch.tensor(
            [
                [
                    audition_level.value["value"],
                    audition_tone.value["value"],
                    audition_drive.value["value"],
                ]
            ],
            dtype=audition_input.dtype,
        )
        / 100
    )
    trained_model.eval()
    with torch.no_grad():
        audition_output = trained_model(
            audition_input.unsqueeze(0).to(device), _controls.to(device)
        )[0].cpu()

    _signals = {
        "Audition input": audition_input,
        "Audition output": audition_output,
    }
    mo.vstack(
        [mo.plain(audition_name), audio_players(_signals, audition_rate)]
    )
    return (audition_output,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Compare the waveforms

    The left plot shows the whole clip, which is good for seeing changes in level. The right plot zooms in on about 46 ms (roughly two cycles of a low E string) so we can see changes to the shape of the waveform, such as the clipping added by the drive. The excerpt is centred on the loudest part of the input and starts after the first `history_frames` samples, since those outputs are calculated partly from zero padding. The shaded region on the left plot shows where the excerpt comes from.
    """)
    return


@app.cell
def _(
    audition_input,
    audition_output,
    audition_rate,
    plt,
    torch,
    trained_model,
):
    _signals = {
        "Audition input": audition_input,
        "Audition output": audition_output,
    }
    _rate = audition_rate
    _frames = audition_output.shape[-1]
    # skip the warm-up samples that were calculated from the zero padding
    _warm_up = (
        trained_model.history_frames
        if _frames > trained_model.history_frames
        else 0
    )
    _length = min(_frames - _warm_up, max(1, round(0.046 * _rate)))
    _peak = (
        _warm_up
        + audition_input[..., _warm_up:].abs().amax(dim=0).argmax().item()
    )
    _start = max(_warm_up, min(_peak - _length // 2, _frames - _length))
    _stop = _start + _length

    _fig, (_full, _detail) = plt.subplots(
        1, 2, figsize=(12, 3.5), layout="constrained"
    )
    _time = torch.arange(_frames) / _rate
    for _label, _signal in _signals.items():
        for _channel, _waveform in enumerate(_signal):
            _line_label = (
                f"{_label} (channel {_channel + 1})"
                if len(_signal) > 1
                else _label
            )
            _full.plot(_time, _waveform, label=_line_label, alpha=0.8)
            _detail.plot(
                _time[_start:_stop] * 1_000, _waveform[_start:_stop], alpha=0.8
            )
    _full.axvspan(_start / _rate, _stop / _rate, color="grey", alpha=0.15)
    _full.set(xlabel="Time (s)", ylabel="Amplitude", title="Full clip")
    _detail.set(
        xlabel="Time (ms)", ylabel="Amplitude", title="Waveform detail"
    )
    _full.legend()
    plt.close(_fig)
    _fig
    return


if __name__ == "__main__":
    app.run()
