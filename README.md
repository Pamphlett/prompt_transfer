Please inspect my current DINO-Foresight / flow-matching repository and implement a minimal-intrusion residual / anchor Flow Matching variant for future latent prediction.

This implementation will be reviewed carefully by Claude, so please be precise, conservative, and explicit. Do not do unnecessary refactoring. First understand the existing codebase, then make the smallest safe changes.

## Goal

The current implementation is direct / absolute FM:
- the model predicts the future latent `z_target` directly.

I want to add a residual / anchor FM mode:
- define `z_anchor` as the latent of the last observed frame
- define `z_target` as the future latent to predict
- define the residual target:
  `r_target = z_target - z_anchor`

In residual mode:
- train the model to predict `r_target` instead of `z_target`
- reconstruct the final predicted latent as:
  `z_pred = z_anchor + r_pred`

## Important assumptions

- If the input contains multiple observed history frames, `z_anchor` must be the latent of the **last observed frame**
- If the current implementation only supports single-step future prediction, implement single-step residual FM first
- Keep the dataset, decoder, optimizer, scheduler, evaluation protocol, and visualization pipeline unchanged unless absolutely necessary
- The purpose is to change the **FM target parameterization**, not to redesign the project

## Required behavior

Please add a configurable switch such as:

- `fm_target_mode: absolute | residual`

Behavior:
- `absolute`: preserve current behavior exactly
- `residual`: use anchor residual FM

In `residual` mode:

- `z_anchor = last observed latent`
- `r_target = z_target - z_anchor`
- model output is interpreted as `r_pred`
- final reconstructed latent is:
  `z_pred = z_anchor + r_pred`

## What I need you to do

### 1. First inspect and explain the current implementation

Before changing anything, identify and explain:

- where the FM model forward pass is defined
- where the training loss is computed
- where the future target latent is prepared
- how observed / history latents are organized
- how inference / sampling currently generates the predicted future latent
- how config / args / checkpoint loading are organized

Do not blindly patch code. First explain the current logic.

### 2. Implement residual / anchor FM with minimal code changes

Please patch the code so that:

#### Training
- in `absolute` mode, keep current behavior exactly
- in `residual` mode, switch the target from `z_target` to `r_target`
- if the current FM interpolation / path construction / noise sampling / velocity target is defined using the target latent, adapt it consistently into residual space
- do not accidentally mix absolute-space and residual-space targets

#### Inference / sampling
- in `residual` mode, interpret model output as `r_pred`
- reconstruct `z_pred = z_anchor + r_pred`
- all downstream decoding / metrics / visualization should use reconstructed `z_pred`

#### Evaluation
Keep existing metrics based on final `z_pred`, for example:
- latent MSE
- latent cosine
- motion magnitude ratio
- RGB PSNR
- GT decoder PSNR

If easy to add, also log:
- residual target norm
- residual prediction norm
- residual MSE
- residual cosine

### 3. Anchor definition must be explicit

Please document clearly in comments:

Given observed history:
`[z_{t-n+1}, ..., z_t]`

and future target:
`z_{t+k}`

define:
- `z_anchor = z_t`
- `r_target = z_{t+k} - z_t`

No ambiguous anchor definition. The default anchor must always be the last observed latent.

### 4. Keep the comparison fair

This residual FM implementation must be directly comparable to the current direct FM baseline:

- same dataset
- same batch size
- same optimizer
- same LR / scheduler
- same decoder
- same evaluation pipeline
- same checkpoint saving logic

Apart from switching target parameterization, keep everything else unchanged as much as possible.

### 5. Add config / CLI support

Please add whatever is minimally necessary so I can run:

- the original absolute baseline
- the new residual FM mode

Examples:
- `--fm_target_mode absolute`
- `--fm_target_mode residual`

Please keep backward compatibility whenever possible.

### 6. Run sanity checks

Please verify and report:

1. absolute mode still trains and evaluates correctly
2. residual mode can run forward, compute loss, backprop, and save checkpoints
3. in residual mode, if the model predicts zero residual, then `z_pred ≈ z_anchor`
4. shapes / dtypes / devices remain correct
5. no silent tensor detach or gradient break is introduced

If any part of the repository makes this tricky, state it explicitly.

## Output format

Please structure your response exactly as follows:

### A. Key code locations
List:
- file path
- class / function
- what it currently does in the direct FM pipeline

### B. Modification plan
Explain:
- what you changed
- why you changed it
- how residual FM is integrated with minimal intrusion

### C. Exact code patches
Provide directly usable code:
- full function replacements or exact code blocks
- avoid vague pseudocode
- clearly indicate which file each patch belongs to

### D. Run commands
Provide:
- one example command for the absolute baseline
- one example command for residual / anchor FM

### E. Sanity checks
Briefly report:
- what was checked
- expected behavior
- any assumptions

### F. Risk points
List likely failure points, such as:
- forgetting to add anchor back during evaluation
- interpreting residual outputs as absolute latent during sampling
- mixing residual-space and absolute-space metrics
- resume / checkpoint compatibility issues
- using the wrong observed latent as anchor

## Constraints

- prioritize the smallest possible code change
- do not do unrelated refactoring
- do not rename large project components unnecessarily
- helper functions are allowed, but keep them minimal
- if uncertain, state assumptions clearly instead of making large speculative changes

If after inspecting the repository you find that the current implementation is not literally “predicting future latent directly” but uses another FM parameterization internally, first explain the real current behavior, then adapt it into an equivalent anchor-residual version with minimal changes.
