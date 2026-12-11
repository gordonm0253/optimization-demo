# Gradient Descent Optimizer Visualization

A browser-based CS 4782 demo for comparing SGD, SGD with Momentum, and Adam. Start the optimizers at the same point, watch their paths across a 3D loss surface, and compare their loss at each step in a synchronized chart.

## Run locally

Open `index.html` directly in a browser with WebGL enabled. The demo runs as a static page and needs internet access to load Three.js r128 from a CDN.

If your browser blocks scripts when opening the file directly, run this command from the project directory with Python 3.

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local demo](http://127.0.0.1:8000/) in your browser.

## Compare the optimizers

1. Pick a **Loss landscape**. **Winding ravine** has a curved valley, **Tilted bowl** has a steep axis and a shallow one, and **Rippled basin** has an uneven surface. Each landscape has three preset **Start positions** and its own default hyperparameters.
2. Select the optimizers to compare. Set **Learning rate α** for all three and **Momentum / Adam β1** for SGD with Momentum and Adam. These settings determine the paths when a new run starts. **Sim speed** controls playback and can be changed during a run.
3. Click **Run** to animate 320 updates. Hover over the loss chart to read each visible optimizer’s loss at a specific step. Use **Pause** and **Resume** to inspect a run, or **Reset** to clear it and keep your settings.

Drag the 3D view to orbit, scroll to zoom, or right-drag to pan. On a touchscreen, drag to orbit and pinch to zoom.

The demo labels plain gradient descent **SGD**. All three methods use deterministic finite-difference gradients of the selected two-variable loss function.

### Try a learning-rate comparison

Select **Winding ravine** and **Rocky ridge**. Leave all three optimizers selected and run with the default learning rate of `0.06` and momentum / β1 of `0.80`. After the run finishes, change only the learning rate to `0.30` and click **Run Again**. At step 320, SGD’s loss is about `0.00053` in the first run and `46.4` in the second. Compare how Momentum and Adam respond to the same change.

## Project files

- [index.html](index.html) defines the page and its controls.
- [styles.css](styles.css) handles layout and styling.
- [app.js](app.js) defines the loss functions, start presets, optimizer updates, and visualizations.
