# Ambiente no Windows (GTX 1650, 4 GB)

Sua placa NVIDIA é a GTX 1650. A Radeon listada é a gráfica integrada e não é usada no treino.
O driver da NVIDIA (31.0.15.5244) parece ser da família 552.xx, que aceita CUDA 12.x. Confirme com `nvidia-smi`.

## 1. Criar um ambiente virtual (venv do Python)

Crie o ambiente **fora do OneDrive** (por exemplo em `C:\venvs\bball`), porque ele tem milhares de arquivos e o OneDrive
tentaria sincronizar todos. Além disso, caminhos com acento e espaço (como "Visão Computacional") dão problema em
algumas bibliotecas.

Veja quais versões do Python você tem e use uma delas:

```powershell
py -0
py -3.14 -m venv C:\venvs\bball
C:\venvs\bball\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Troque `3.14` pela versão que o `py -0` mostrar. Se aparecer `No suitable Python runtime found`, você pediu uma versão
que não está instalada. No seu computador o Python é o 3.14 e as bibliotecas do projeto instalaram normalmente nele.

Se o PowerShell bloquear o script de ativação, rode antes: `Set-ExecutionPolicy -Scope Process Bypass`.

## 2. Instalar o PyTorch com CUDA (antes do resto)

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Deve imprimir `True NVIDIA GeForce GTX 1650`. Se imprimir `False`, o PyTorch instalado é a versão só de CPU;
desinstale (`pip uninstall torch torchvision`) e repita o comando acima. Se o `cu126` falhar, tente `cu124`.

## 3. Instalar as dependências do projeto

```powershell
cd "C:\Users\lucas\Saida one drive\Documentos\Mestrado\Visão Computacional\Trabalho1_NBA_Deteccao"
pip install -r requirements.txt
pip install jupyter
python -m jupyterlab
```

Use `python -m jupyterlab` em vez de `jupyter lab`: assim funciona mesmo quando o PowerShell diz que o comando
`jupyter` não é reconhecido logo depois da instalação.

Abra os notebooks pela pasta `notebooks/`, para os caminhos relativos funcionarem.

## 4. Problemas comuns

| Sintoma | O que fazer |
|---|---|
| `CUDA out of memory` no treino | Em `01_treino`, troque `BATCH = 8` por `4` (ou `2`) |
| Perda `nan` logo nas primeiras épocas | Troque `AMP = True` por `AMP = False` (comum em GPUs da série 16) |
| `ModuleNotFoundError: lap` ao rastrear | `pip install lapx` |
| EasyOCR demora na primeira vez | Ele baixa os modelos de OCR; precisa de internet só nessa primeira execução |
| Vídeo de saída não abre no navegador | Instale o ffmpeg (o pipeline reencoda em H.264 sozinho quando o ffmpeg existe) ou abra no VLC |
| OneDrive sincronizando arquivos grandes | Pause a sincronização durante o treino, ou rode o treino numa pasta fora do OneDrive |
| Já existe uma `.venv` dentro da pasta do OneDrive | Crie a nova em `C:\venvs\bball`, reinstale tudo e depois apague a `.venv` antiga da pasta do OneDrive |

## 5. Plano B: Colab

Se a GTX 1650 não der conta, copie a pasta `data/` para o Google Drive e rode o notebook 01 no Colab com GPU.
Ajuste `ROOT` na primeira célula para o caminho no Drive.
