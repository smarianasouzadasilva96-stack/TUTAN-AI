# TUTAN-AI

# VZYN AI · Genesis 160M

Laboratório experimental com duas variantes independentes do Pythia 160M:
- Original: EleutherAI/pythia-160m, revisão step0. Carregado diretamente da origem; sem treinamento, sem alteração de arquitetura/tokenizador e sem sobrescrita.
- Português: cópia do step0 com pré-treinamento causal exclusivamente no corpus da Wikipédia em português (wikimedia/wikipedia, configuração 20231101.pt). O corpus pode conter nomes e citações estrangeiras. Não há fine-tuning de instruções.

O painel estático permite selecionar a variante e gerar continuações de texto através do servidor local. O original gera texto aleatório; a variante PT permanece indisponível até você criar um checkpoint. Um treinamento curto não garante fluência.

## Treinar com GPU
Abra o notebook no Colab, selecione GPU e rode as células. Ou, em um computador:
```sh
python -m pip install -r requirements.txt
python train.py --steps 1000 --output models/vzyn-pt
```
Continue com `python train.py --steps 2000 --output models/vzyn-pt --resume` mantendo os demais parâmetros.
Para usar o checkpoint obtido no Colab, copie a pasta para `models/vzyn-pt` ou configure VZYN_PT_MODEL.

## Testar
```sh
python -m uvicorn serve:app --host 127.0.0.1 --port 8000
```
Abra http://127.0.0.1:8000. O GitHub Pages também pode conectar a esse endereço se permitido pelo navegador. O primeiro uso baixa o original; internet e memória são necessárias. O servidor é local, não o exponha publicamente.
GitHub Pages hospeda apenas o frontend, não executa Python ou treinamento.

## Créditos
Modelo original: https://huggingface.co/EleutherAI/pythia-160m/tree/step0 (Apache-2.0).
Corpus: https://huggingface.co/datasets/wikimedia/wikipedia (CC BY-SA 3.0/GFDL). Consulte a página para atribuição e condições dos textos.
