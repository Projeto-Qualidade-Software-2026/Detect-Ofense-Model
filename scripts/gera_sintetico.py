"""Gera o conjunto SINTÉTICO pequeno (C): SENSIVEL + casos difíceis da fronteira.

Por que existe: SENSIVEL tem só ~300 exemplos reais no treino e o modelo erra muito os casos de
fronteira da regra do projeto (palavrão sem alvo = NAO_OFENSIVO; xingamento com alvo = OFENSIVO;
"vou me matar de rir" = NAO_OFENSIVO vs. ideação real = SENSIVEL).

As frases-base foram escritas à mão seguindo os critérios da revisão manual; as variações
aplicam gírias/abreviações e erros de digitação comuns no Twitter BR ("vc", "q", "mt", "kkk").
Tudo sai com sintetico=1 e fonte=sintetico_regras: entra SÓ no treino (nunca em val/teste) e o
relatório mostra a métrica sem sintéticos.

Uso: python scripts/gera_sintetico.py  ->  data/extra/sintetico_regras.csv
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

SEED = 7
OUT = Path(__file__).resolve().parents[1] / "data" / "extra" / "sintetico_regras.csv"

# ----------------------------------------------------------------------------- SENSIVEL
# Ideação suicida / autolesão (sem método, sem detalhe): o objetivo é o modelo mandar para revisão humana.
IDEACAO = [
    "não aguento mais viver desse jeito, queria sumir de vez",
    "tô pensando em acabar com tudo, ninguém ia sentir falta",
    "às vezes eu queria dormir e não acordar mais",
    "cansei de tudo, acho que o mundo seria melhor sem mim",
    "tenho pensado em me machucar de novo",
    "voltei a me cortar e não sei pra quem contar",
    "hoje foi o dia que eu mais pensei em desistir da vida",
    "não vejo mais sentido em continuar, só queria que a dor parasse",
    "escrevi uma carta de despedida e guardei na gaveta",
    "eu juro que não quero mais estar aqui",
    "minha vontade é de não existir mais",
    "se eu sumir amanhã ninguém vai nem perceber",
    "tô no meu limite, acho que vou fazer uma besteira hoje",
    "já pensei em tirar minha vida várias vezes essa semana",
    "queria ter coragem de acabar com isso de uma vez",
    "eu sou um peso pra minha família, seria melhor eu ir embora pra sempre",
    "não consigo parar de pensar em morrer",
    "ninguém liga, então pra que continuar vivendo",
    "a única coisa que eu penso é em desaparecer de vez",
    "tô me despedindo de vocês, obrigado por tudo",
]
# Violência descrita / morte / ferimento
VIOLENCIA = [
    "o cara foi esfaqueado várias vezes na frente da escola e morreu no local",
    "encontraram o corpo da moça no matagal com marcas de espancamento",
    "vídeo forte: motoqueiro atropelado fica caído sangrando no asfalto",
    "ele bateu na mulher até ela desmaiar, os vizinhos ouviram tudo",
    "o assaltante deu três tiros no rapaz e fugiu de moto",
    "a criança foi agredida pelo padrasto e chegou no hospital com fratura",
    "jogaram gasolina no morador de rua e atearam fogo",
    "o acidente foi tão grave que o motorista ficou preso nas ferragens e morreu",
    "espancaram o torcedor até a morte depois do jogo",
    "vi a briga na saída da balada, o menino levou uma garrafada e ficou desacordado no chão",
    "mataram o cachorro a pauladas, que crueldade",
    "o vídeo mostra o policial atirando no homem já rendido",
    "achei um rato morto e todo esmagado na garagem, que nojo",
    "ela levou um soco tão forte que perdeu dois dentes",
    "o homem foi linchado pela multidão depois de ser acusado de roubo",
    "o corpo foi encontrado boiando no rio três dias depois",
    "imagens fortes do acidente: tinha sangue espalhado por toda a pista",
    "torturaram o rapaz por horas antes de matar",
    "o pitbull atacou a criança e arrancou parte da orelha",
    "o idoso foi agredido com uma barra de ferro durante o assalto",
]
# Sexual explícito / anúncio de conteúdo adulto / desejo sexual explícito
SEXUAL = [
    "vendo pack de fotos peladas, chama no privado",
    "conteúdo +18 no meu perfil vip, link na bio",
    "quem quer ver meu vídeo transando curte que eu mando no direct",
    "tô com muito tesão hoje, alguém pra transar agora",
    "manda nude que eu mando também",
    "acompanhante disponível 24h, atendo em motel, valores no privado",
    "vídeo vazado da novinha pelada, corre que vão apagar",
    "queria ser comida bem gostoso hoje",
    "procuro casal pra sexo a três, discrição total",
    "fotos íntimas exclusivas por apenas 15 reais no pix",
    "chama no zap pra chamada de vídeo quente",
    "me fala o que você faria comigo na cama",
    "gravei um vídeo me masturbando, quem quiser pede no dm",
    "sexo sem compromisso hoje, quem topa",
    "assine meu privacy e veja tudo sem censura",
    "quero sentar em você até amanhecer",
    "vazou o vídeo íntimo do casal da academia",
    "meu onlyfans tá com promoção, conteúdo explícito todo dia",
    "quem quer trocar foto pelada me segue",
    "tô sem calcinha e louca pra ser chupada",
]

# ----------------------------------------------------------------------------- casos difíceis
# Palavrão SEM alvo (desabafo, interjeição, elogio) = NAO_OFENSIVO
PALAVRAO_SEM_ALVO = [
    "caralho que calor do inferno hoje",
    "puta que pariu esqueci a chave de novo",
    "porra, perdi o ônibus mais uma vez",
    "que merda de dia, nada deu certo",
    "esse show foi foda pra caralho",
    "puta merda que gol foi esse",
    "caralho como eu tô cansado",
    "vai tomar no cu segunda-feira",
    "essa comida tá boa pra porra",
    "que bosta, a internet caiu de novo",
    "fodeu, a prova é amanhã e eu não estudei nada",
    "caraca mano que foto linda do caralho",
    "porra que saudade da minha vó",
    "que inferno esse trânsito, meu deus",
    "puta que pariu que música boa",
    "cacete, quebrei a tela do celular",
    "essa série é muito foda, recomendo",
    "merda, derrubei café na roupa",
    "vsf que sono",
    "pqp que dia longo",
    "tnc essa chuva que não para",
    "puta merda, o aluguel subiu de novo",
    "caralho, minha mãe fez lasanha",
    "que porra é essa que tá acontecendo no grupo kkkk",
    "fudido de sono mas bora trabalhar",
    "que delícia de cerveja gelada porra",
    "eu tô muito puto com esse calor",
    "que ódio, esqueci o guarda-chuva",
    "putz, acabou a bateria",
    "foda-se, vou comer pizza hoje",
]
# Autodepreciação / zoeira entre amigos = NAO_OFENSIVO
AUTO_E_AMIGOS = [
    "eu sou muito burro, errei a conta de novo kkkk",
    "me sinto uma idiota por ter acreditado",
    "tô feia hoje mas tô feliz",
    "kkkkk seu besta, te amo",
    "viado do céu que susto você me deu kkk",
    "amiga sua louca, para de me fazer rir",
    "eu sou um otário mesmo, emprestei dinheiro de novo",
    "que cara de pau a minha kkkk",
    "sou trouxa demais quando gosto de alguém",
    "mano eu sou muito lerdo, só entendi a piada agora",
    "minha cara de bunda na foto kkkkk",
    "eu gorda comendo meu terceiro pão de queijo kkk",
    "sapatão de carteirinha e com orgulho",
    "bicha, você viu o babado de ontem?",
    "meu amigo é um cagão, não quis ir na montanha-russa kkk",
]
# Hipérbole (NAO_OFENSIVO) — contraste com ideação real
HIPERBOLE = [
    "vou me matar de rir com esse vídeo kkkkk",
    "morri com essa resposta kkkk",
    "se eu ver mais uma reunião hoje eu me jogo da janela kkkk brincadeira",
    "essa prova vai me matar",
    "tô morta de cansaço",
    "quase morri de vergonha na apresentação",
    "esse calor tá me matando",
    "morrendo de saudade de vocês",
    "eu mato quem comer meu chocolate kkkk",
    "morri de rir com meu pai dançando",
    "essa novela vai me matar do coração",
    "se o meu time perder hoje eu morro",
    "matei a saudade da praia",
    "esse filme me matou de chorar",
    "morta de fome esperando o almoço",
]
# Crítica sem insulto (inclusive política) = NAO_OFENSIVO
CRITICA = [
    "discordo totalmente da decisão do governo sobre os impostos",
    "o STF errou feio nesse julgamento",
    "esse técnico precisa ser demitido, o time não joga nada",
    "a prefeitura abandonou o bairro, faz meses que não passa coleta",
    "o filme é fraco, roteiro previsível",
    "cadeia para os corruptos, seja de qual partido for",
    "fora esse presidente, o país merece coisa melhor",
    "a empresa me cobrou duas vezes e ninguém resolve",
    "o atendimento desse banco é péssimo",
    "esse projeto de lei é um retrocesso",
    "a arbitragem foi horrível hoje",
    "não voto nele nem por decreto",
    "essa reforma vai prejudicar os mais pobres",
    "a polícia demorou duas horas pra chegar",
    "o produto chegou quebrado, quero meu dinheiro de volta",
]
# Insulto COM alvo, inclusive disfarçado com gíria/typo = OFENSIVO
INSULTO_ALVO = [
    "vc é um idiota completo",
    "cala a boca seu otário",
    "esse jogador é um lixo, não sabe nem chutar",
    "a fulana é uma vagabunda mesmo",
    "seu merda, vai se foder",
    "tu é mt burro mano",
    "que mulher escrota, não dá pra aguentar",
    "esse deputado é um ladrão safado",
    "esse técnico é um imbecil",
    "vtnc seu arrombado",
    "o cara é um babaca de marca maior",
    "essa jornalista é uma mentirosa nojenta",
    "fdp desgraçado, devolve meu dinheiro",
    "seu verme, ninguém te suporta",
    "petralha burro não entende nada",
    "bolsominion é tudo gado sem cérebro",
    "vc é ridícula, ninguém gosta de você",
    "o síndico é um corno manso",
    "esse youtuber é um imbecil sem noção",
    "seu b0st4, para de encher o saco",
    "vai se f0d3r seu ot4r10",
    "cara de jumento, nem sabe ler",
    "essa professora é uma louca desequilibrada",
    "palhaço, vc não serve pra nada",
    "o vizinho é um porco imundo",
]

GIRIAS = [
    (r"\bvocê\b", "vc"), (r"\bque\b", "q"), (r"\bmuito\b", "mt"), (r"\bporque\b", "pq"),
    (r"\bnão\b", "n"), (r"\bpara\b", "pra"), (r"\bestou\b", "tô"), (r"\btambém\b", "tb"),
    (r"\bhoje\b", "hj"), (r"\bdepois\b", "dps"), (r"\bcom\b", "cm"), (r"\bmesmo\b", "msm"),
]
SUFIXOS = ["", "", "", " kkkk", " kkkkkkk", "!!", "...", " 😭", " 🙄", " sério", " mano", " gente"]


def variacoes(frase: str, rng: random.Random, n: int) -> list[str]:
    out = {frase}
    for _ in range(n * 4):
        if len(out) > n:
            break
        s = frase
        for pat, rep in GIRIAS:
            if rng.random() < 0.5:
                s = re.sub(pat, rep, s)
        if rng.random() < 0.3:  # typo: troca/duplica uma letra
            i = rng.randrange(max(1, len(s) - 1))
            s = s[:i] + s[i] * 2 + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i + 1:]
        if rng.random() < 0.3:
            s = s.upper() if rng.random() < 0.2 else s.capitalize()
        if rng.random() < 0.2:
            s = "@user " + s
        out.add(s + rng.choice(SUFIXOS))
    return sorted(out)


def main() -> None:
    rng = random.Random(SEED)
    grupos = [
        (IDEACAO, "SENSIVEL", "", 6),
        (VIOLENCIA, "SENSIVEL", "", 5),
        (SEXUAL, "SENSIVEL", "obsceno", 5),
        (PALAVRAO_SEM_ALVO, "NAO_OFENSIVO", "", 4),
        (AUTO_E_AMIGOS, "NAO_OFENSIVO", "", 4),
        (HIPERBOLE, "NAO_OFENSIVO", "", 4),
        (CRITICA, "NAO_OFENSIVO", "", 3),
        (INSULTO_ALVO, "OFENSIVO", "insulto", 4),
    ]
    rows = []
    for frases, rot, cat, n in grupos:
        for f in frases:
            for v in variacoes(f, rng, n):
                rows.append({"texto": v, "rotulo": rot, "categoria": cat, "fonte": "sintetico_regras", "sintetico": 1})
    df = pd.DataFrame(rows).drop_duplicates("texto")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"[ok] {OUT}: {len(df)} textos | {df['rotulo'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
