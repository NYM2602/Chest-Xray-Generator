# Chest-Xray-Generator
A Streamlit-based application for generating synthetic chest X-ray images using seven generative models (cGAN, ACGAN, BiGAN, CVAE, FVSBN, CNADE, and Diffusion), featuring explainable AI (XAI), interactive visualization, and comparative performance evaluation.

## X-ray Studio

A local Streamlit interface for the AI442 chest X-ray project. It runs independently of Colab and the training dataset. All outputs are experimental. Do not use them for diagnosis or upload identifiable medical images.

## Application Preview

### Overview

Explore the four classes in the 21,165-image dataset and see which explanation method each model uses. The notebook gallery lets you browse saved examples from ACGAN, cGAN, and CVAE before loading any weights.

![Overview showing the dataset summary, archived ACGAN samples, and model guide](assets/screenshots/overview.webp)

### Generate

Choose a model, set the seed and batch size, and select a class for conditional models. This example uses cGAN to generate four synthetic images with the COVID label and seed 42. Download individual PNGs or save the batch as a ZIP.

![Generate page showing four synthetic cGAN chest X-rays for the COVID class with seed 42](assets/screenshots/generate.webp)

### Explainability

Select a model to see how its explanation works. In this ACGAN example, the COVID label stays fixed while the generator moves between two noise vectors. Follow the sequence to see which features change and which stay consistent.

![ACGAN latent interpolation with the COVID label held fixed across the sequence](assets/screenshots/explainability.webp)

### Compare

Use **Notebook metrics** to switch between FID, KID mean, KID standard deviation, and diversity. The chart below shows FID, where lower values indicate a closer match to the reference images in feature space. Open **Side by side** to compare fresh samples and generation times.

![Compare page showing a horizontal FID chart for all seven models](assets/screenshots/compare.webp)

### Assistant

Open **Assistant** in the sidebar. Offline mode uses a rule-based planner, the project knowledge base and the current metrics CSV. It works without an API key. Model descriptions and score comparisons work without checkpoints. Generating images and computing explanations require the corresponding local weights.

Try these messages in order.

1. **Compare cGAN and ACGAN** shows how their training differs and displays the recorded scores.
2. **Generate 2 COVID images using the lowest FID** looks up the results, selects the lowest-FID conditional model and runs the existing sampler. The reply shows the tool sequence, seed, elapsed time and image downloads.
3. **Generate 2 Normal images with CVAE** creates a new batch.
4. **Run XAI on sample 2** uses the second image from that batch. CVAE shows its reconstruction and occlusion map. For cGAN and ACGAN, each selected original appears beside its change map.
5. **What is its FID?** looks up the model from the previous answer.

In Offline mode, the default recommendation criterion is lowest FID. Ask for highest diversity or lowest KID mean to change the criterion. The six conditional models share an evaluation set. Diffusion's Normal-only evaluation used a different reference set with training overlap. The CSV contains recorded results and does not evaluate new weights.

For example, ask **Generate 4 COVID images with ACGAN** and then **Perform XAI on them**. To inspect just one image, ask **Run XAI on sample 3**. The app saves each cGAN and ACGAN noise vector locally with its original image. It keeps the class fixed, moves the vector 25%, 50%, 75% and 100% toward zero, and averages the absolute pixel differences from that original. Orange highlights the largest changes within each image. This shows generator sensitivity and has no diagnostic meaning.

For FVSBN, try **Generate 3 Normal images with FVSBN** followed by **Use XAI on them**. Each row shows the binary image, the learned weights for the target pixel at (32, 32), and the contributions of the active pixels in that image. The weights stay the same across samples for a fixed target. Ask **Use XAI on sample 2** to see just the second image.

The assistant and Generate share the latest batch in this session. A new batch replaces the previous one. Batches created before this update need to be generated again to capture their noise vectors. Use Explainability for image uploads, other target pixels or diffusion timesteps. Clear chat removes the conversation, while the latest batch remains available. Keep patient data out of chat.

#### Load API keys from a local .env file

You can skip this section for Offline mode. To use Gemini or OpenAI, create a file named `.env` beside `app.py`. The app reads it automatically at startup. Use the commands below from the project folder after installing Python 3.12 and creating the virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Fill in `GEMINI_API_KEY`, `OPENAI_API_KEY`, or both. Save the file as `.env`, not `.env.txt`. Keep real keys out of `.env.example` and Git. On macOS or Linux, copy the template with `cp -n .env.example .env` and edit it locally.

To check which keys are present without printing them, then launch the app, run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -c "import os; from dotenv import load_dotenv; load_dotenv('.env'); print('Gemini:', bool(os.getenv('GEMINI_API_KEY', '').strip())); print('OpenAI:', bool(os.getenv('OPENAI_API_KEY', '').strip()))"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose the provider under **Assistant → Assistant mode**. Existing shell variables take precedence. Restart Streamlit after editing the file. The shell commands below are an alternative to using a file.

#### Choose an assistant mode

Open **Assistant → Assistant mode**. **OpenAI** is selected by default. If `OPENAI_API_KEY` is missing, the app shows a warning and uses **Offline**. You can choose **Gemini** or **Offline** at any time. The app remembers your choice when you change pages in the same session. **Gemini** and **OpenAI** receive the seven models’ recorded scores, evaluation details, metric definitions and model descriptions. They interpret your question and write their own answers. For example, asking which model performed best without specifying a metric leaves the choice of metric to the provider. The app validates requests for generation and XAI and runs those experiments locally. Install the current requirements before starting the app.

After installing the dependencies in [Run with Python 3.12](#run-with-python-312), stop any running server with Ctrl+C. Run your preferred block from the project folder in PowerShell. Select that provider in the app after it starts.

**Offline**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Gemini** · [Get a Gemini API key](https://aistudio.google.com/apikey)

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Gemini API key" -AsSecureString)).Password
$env:GEMINI_MODEL = "gemini-3.6-flash"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**OpenAI** · [Get an OpenAI API key](https://platform.openai.com/api-keys)

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "OpenAI API key" -AsSecureString)).Password
$env:OPENAI_MODEL = "gpt-4.1-mini"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To switch between both providers without restarting, set both keys in the same shell before launching once. The model lines are optional and show the defaults. Use a model with function calling enabled for your account. PowerShell keeps these settings for the current session.

**macOS or Linux (Bash)**

```bash
# Skip either prompt if you do not need that provider. Skip both for Offline.
read -rsp "Gemini API key: " GEMINI_API_KEY && echo
export GEMINI_API_KEY GEMINI_MODEL=gemini-3.6-flash
read -rsp "OpenAI API key: " OPENAI_API_KEY && echo
export OPENAI_API_KEY OPENAI_MODEL=gpt-4.1-mini
.venv/bin/python -m streamlit run app.py
```

**Privacy and fallback.** API calls may incur charges. Keep keys out of Git. The selected provider can receive your question, up to six recent text messages, selection settings, project facts including all recorded scores, and tool definitions. Chat history sent to a provider only includes turns from that provider. Offline conversations and locally blocked questions stay local. Use **Clear chat** to start over. Images and weights stay local. If a key is missing or a call fails, the app shows a notice and uses local rules. It never automatically switches to another paid provider.

Run the assistant tests from the project root in the project environment with `python -m unittest discover -s tests -p "test_assistant*.py"`. The tests simulate API responses and do not require a paid account.

## Run with Python 3.12

Install Python 3.12 and open a terminal in the project folder containing `app.py`. The commands below create a virtual environment and use its Python directly. If you already have a 3.12 environment, skip the first line.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python --version
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Check that the version starts with `Python 3.12`. To launch the app again, run just the last command for your operating system. A CUDA result of `False` means the app will use the CPU.

The overview and recorded results work immediately. For live inference, put at least one trained file in weights/ and refresh the app. Checkpoint files are not bundled. Use the same Python environment for Streamlit and PyTorch. CUDA is selected automatically if available. For NVIDIA support install a compatible PyTorch build from https://pytorch.org/get-started/locally/ inside that environment. Start with one image on a 4 GB GPU. The cache retains one model per browser session. Close extra tabs if memory is limited.

## Your files

| Model | Recognized files, in order of preference | Used for explanation |
| --- | --- | --- |
| cGAN | cgan.pth | Generator interpolation |
| ACGAN | acgan.pth | Generator interpolation |
| BiGAN | bigan.pth, bigan_covid_model.pth, bigan_covid_model.pkl | Encoder and generator reconstruction error |
| CVAE | cvae.pth, best_cvae.pth | Encoder KL sensitivity and mean reconstruction |
| FVSBN | fvsbn.pth, best_fvsbn.pth | Direct pixel weights and contributions |
| CNADE | cnade.pth, nade_model.pth, nade_model.pkl | Integrated gradients for one observed pixel |
| Diffusion | diffusion.pth, diffusion_model.pth, diffusion_model.pkl | Change in predicted noise after occlusion |

The loader also checks lowercase model names ending in _checkpoint.pth or .pkl. Keep only one active file per model. The sidebar shows the selected filename. Rerun generation after replacing files. Save PyTorch files using torch.save, and plain Pickle files using pickle.dump. Changing the extension alone does not convert them.

PyTorch files load with weights_only=True. Supported payloads include raw state dictionaries and dictionaries containing generator_state_dict, model_state_dict, model_state, state_dict or model. BiGAN uses encoder_state_dict for reconstruction. Discriminator and optimizer weights are unnecessary for these inference tasks. The three notebook Pickle layouts are supported. Only enable the sidebar Pickle option for trusted files. Plain pickle deserialization can execute arbitrary code. Keep this app local and do not accept checkpoint uploads from strangers.

Defaults match the Phase 2 notebook. Grayscale 64 × 64, class order COVID, Lung_Opacity, Normal, Viral Pneumonia. Latent dimension 100, CNADE hidden dimension 128, FVSBN threshold 0.5. Diffusion uses the Normal subset, a 64-base-channel unconditional U-Net, a linear beta schedule from 0.0001 to 0.02, and 1,000 steps. The loader reads available configuration fields. If you changed your training architecture, update the corresponding module before using the weights.

## Quick demonstration

1. Open Overview to see previously generated grids and model descriptions.
2. Choose Generate, select an available model, then save individual PNGs or a ZIP. The exported samples keep the original 64 × 64 resolution.
3. In Explainability, select the same cGAN or ACGAN model to inspect the latest batch. Choose **New interpolation** for a separate demonstration between two random vectors. The demonstration is also available without a saved batch. For the other five models, choose a sample from the latest Generate batch in this session or upload a de-identified chest X-ray (PNG or JPEG). An upload takes precedence until you remove it. Review the preview and select the matching class when applicable. The app converts images to 64 × 64 grayscale and does not verify their content.
4. Open Compare to explore recorded scores. Add two or more models to compare fresh images with the same seed and view single-sample times. Different architectures use randomness differently. Diffusion can take much longer than GANs.

The gallery contains three archived sample grids. The scores in `data/metrics.csv` come from the Phase 2 notebook and stay fixed when you switch checkpoints. Binary outputs from FVSBN and CNADE can affect comparisons with grayscale images.

## Check the actual files

From the project directory run the following with your environment's Python. On Windows replace python with .venv\Scripts\python.exe if the environment is inactive.

```bash
python tests/test_models.py
```

For trusted Pickle files add --trust-pickle. For the entire diffusion schedule add --full. The default two-step diffusion check tests code compatibility only. The script runs on CPU, checks strict parameter loading and finite weights, generates one image and runs the explanation. Missing files are reported separately and give a nonzero exit status. A pass does not measure training quality.

## Code map

- app.py handles sidebar navigation and device selection. views/ contains the five screens.
- chatbot/ contains the project knowledge base, assistant tools, prompts and routing logic.
- architectures/ contains the model classes from the Phase 2 notebook. generation/ contains inference routines. The GAN models share a sampler.
- xai/ contains the explanation algorithms. ACGAN shares cGAN's interpolation routine.
- utils/ holds checkpoint loading, preprocessing and display helpers. assets/ contains the stylesheet and archived figures. .streamlit/config.toml controls the theme.
