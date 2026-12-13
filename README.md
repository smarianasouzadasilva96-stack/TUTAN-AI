# TUTAN-AI — VZYN AI Genesis 160M Evolution (V2)

Modelo experimental com duas variantes independentes:

- **Original:** EleutherAI/pythia-160m, revisão step0, zero treinamento. Sempre carregado diretamente da origem; não sobrescrito.
- **Português:** pré-treinamento causal de uma cópia do Step 0 no corpus da Wikipédia em português. Arquitetura e tokenizador mantidos. Nenhum dado de instruções adicionado. O corpus pode conter nomes/citações estrangeiros.

## Colab
Abra [o notebook Evolution](https://colab.research.google.com/github/smarianasouzadasilva96-stack/TUTAN-AI/blob/main/treinar.ipynb). Ative GPU e execute as etapas na ordem. A conta Google do Drive pode ser independente do GitHub.

O notebook exige que o Drive esteja realmente montado antes do treino. Usa ambiente Python separado com o PyTorch do Colab. Cria `VZYN_AI/vzyn-pt-v2` no Drive e preserva a versão V1. Cada execução acrescenta etapas e continua do último checkpoint completo.

## Melhorias V2
- Partição de artigos por hash: 99% treino, 1% reservado para validação; pequena amostra fixa da validação usada em cada sessão.
- Warmup, AdamW, gradient clipping, precisão mista e gradient checkpointing.
- Logs de loss, tokens processados, velocidade, etapas e perplexidade medida.
- Checkpoints versionados, completos e verificados por tamanho; não apaga versões anteriores.
- Retomada com estado do otimizador, AMP e RNG. O fluxo de texto é reproduzido até o ponto salvo; pode levar tempo.
- Exportação de inferência sem o estado do otimizador.

## Treinar localmente

```sh
python -m pip install -r requirements.txt
python train.py --steps 1000 --output models/vzyn-pt
python train.py --steps 2000 --output models/vzyn-pt --resume
```

Para aproveitar pesos V1, use uma saída V2 nova e `--init-from models/vzyn-pt`. Isso reinicia o otimizador e contadores, não retoma exatamente a sessão anterior; a validação V2 poderá incluir dados vistos no V1.

Com `--seq 256 --batch 2 --accum 8`, 1.000 etapas processam 4.096.000 tokens. É um primeiro experimento, não garantia de fluência. Cada checkpoint completo ocupa vários gigabytes; o VRAM e o tempo de GPU limitam o treino, não a capacidade do Drive. A perda/perplexidade mede previsão de texto, não inteligência geral.

## Exportar e testar
```sh
python export_model.py --root models/vzyn-pt --output vzyn-pt.zip
python test_model.py --root models/vzyn-pt --prompt "O Brasil é um país"
```

Extraia o ZIP exportado em `TUTAN-AI/models` para obter `models/vzyn-pt`; mantenha os checkpoints completos de treinamento no Drive. Se usar o arquivo novo no Termux, atualize o projeto com `git pull`.

```sh
python -m uvicorn serve:app --host 127.0.0.1 --port 8000
```

Abra http://127.0.0.1:8000 ou conecte por GitHub Pages se o navegador permitir. Não exponha essa API local publicamente sem autenticação. A interface estática não executa treinamento.

## Origem e créditos
Pythia: https://huggingface.co/EleutherAI/pythia-160m/tree/step0 (Apache 2.0).
Corpus: https://huggingface.co/datasets/wikimedia/wikipedia (CC BY-SA 3.0/GFDL), configuração 20231101.pt, revisão 5428a5d9ebb8d68732fc1227ebc5e8d5cec28592. Consulte a página para condições e atribuição.
