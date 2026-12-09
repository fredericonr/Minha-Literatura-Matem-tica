Método Iterativo de Gauss-Seidel
- O problema: Resolver sistemas lineares grandes — especialmente matrizes esparsas — sem o custo de operações diretas em matrizes densas, refinando uma solução aproximada passo a passo. A ideia central: Isolamos cada incógnita x_i em sua equação e atualizamos os valores iterativamente.
- Exercicio 5:
{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "id": "RjOwJUJ1Rw1A"
      },
      "outputs": [],
      "source": [
        "import numpy as np\n",
        "\n",
        "\n",
        "def gauss_seidel(A, b, x0, tol=1e-5, max_iter=100):\n",
        "  n = len(b)\n",
        "  x = x0.copy().astype(float)\n",
        "\n",
        "  for k in range(1, max_iter + 1):\n",
        "    x_old = x.copy()\n",
        "\n",
        "    for i in range(n):\n",
        "      s1 = sum(A[i][j] * x[j] for j in range(i))\n",
        "      s2 = sum(A[i][j] * x_old[j] for j in range(i + 1, n))\n",
        "      x[i] = (b[i] - s1 - s2) / A[i][i]\n",
        "\n",
        "    # Critério de paragem: norma do infinito da diferença entre iterações\n",
        "    erro = np.max(np.abs(x - x_old))\n",
        "\n",
        "    if erro < tol:\n",
        "      return x, k, erro\n",
        "\n",
        "  return x, max_iter, erro\n",
        "\n",
        "\n",
        "# Definição do sistema linear Ax = b\n",
        "A = np.array([[10.0, -1.0, 2.0], [-1.0, 11.0, -1.0], [2.0, -1.0, 10.0]])\n",
        "\n",
        "b = np.array([6.0, 22.0, -10.0])\n",
        "x0 = np.array([0.0, 0.0, 0.0])\n",
        "\n",
        "# Execução do método\n",
        "solucao, iteracoes, erro_final = gauss_seidel(A, b, x0)\n",
        "\n",
        "print(f'Número de iterações realizadas: {iteracoes}')\n",
        "print(\n",
        "    f'Solução aproximada: x = {solucao[0]:.6f}, y = {solucao[1]:.6f}, z ='\n",
        "    f' {solucao[2]:.6f}'\n",
        ")\n",
        "print(f'Erro final: {erro_final:.2e}')"
      ]
    }
  ]

} 

- Exercicio 6:
- [Untitled7.ipynb](https://github.com/user-attachments/files/36070482/Untitled7.ipynb)
{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "id": "-esS40FvS9v3"
      },
      "outputs": [],
      "source": [
        "import matplotlib.pyplot as plt\n",
        "import numpy as np\n",
        "\n",
        "# Dados obtidos das iterações\n",
        "k = np.array([0, 1, 2, 3, 4, 5, 6])\n",
        "x = np.array([0.0, 0.600000, 0.988364, 1.000071, 1.000025, 1.000001, 1.000000])\n",
        "y = np.array([0.0, 2.054545, 2.006711, 2.000279, 2.000004, 2.000000, 2.000000])\n",
        "z = np.array(\n",
        "    [0.0, -0.914545, -0.997002, -0.999986, -1.000005, -1.000000, -1.000000]\n",
        ")\n",
        "\n",
        "k_erro = np.array([1, 2, 3, 4, 5, 6])\n",
        "erro = np.array([2.054545, 0.388364, 0.011708, 0.000276, 0.000024, 0.000001])\n",
        "\n",
        "# Configuração da figura com dois subgráficos lado a lado\n",
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
        "\n",
        "# --- Gráfico 7.a: Evolução das Incógnitas ---\n",
        "ax1.plot(k, x, 'o-', linewidth=2, label='$x^{(k)}$')\n",
        "ax1.plot(k, y, 's-', linewidth=2, label='$y^{(k)}$')\n",
        "ax1.plot(k, z, '^--', linewidth=2, label='$z^{(k)}$')\n",
        "ax1.set_xlabel('Número da iteração ($k$)', fontsize=11)\n",
        "ax1.set_ylabel('Valor da incógnita', fontsize=11)\n",
        "ax1.set_title('a) Evolução de $x^{(k)}$, $y^{(k)}$ e $z^{(k)}$ vs $k$', fontsize=12)\n",
        "ax1.set_xticks(k)\n",
        "ax1.grid(True, linestyle='--', alpha=0.7)\n",
        "ax1.legend(fontsize=11)\n",
        "\n",
        "# --- Gráfico 7.b: Erro em Escala Logarítmica ---\n",
        "ax2.semilogy(\n",
        "    k_erro,\n",
        "    erro,\n",
        "    'o-',\n",
        "    color='red',\n",
        "    linewidth=2,\n",
        "    markersize=6,\n",
        "    label='Erro $||x^{(k)} - x^{(k-1)}||_{\\\\infty}$',\n",
        ")\n",
        "ax2.axhline(\n",
        "    y=1e-5,\n",
        "    color='black',\n",
        "    linestyle=':',\n",
        "    linewidth=1.5,\n",
        "    label='Tolerância ($10^{-5}$)',\n",
        ")\n",
        "ax2.set_xlabel('Número da iteração ($k$)', fontsize=11)\n",
        "ax2.set_ylabel('Erro $||x^{(k)} - x^{(k-1)}||_{\\\\infty}$', fontsize=11)\n",
        "ax2.set_title('b) Erro entre Iterações (Escala Semilogarítmica)', fontsize=12)\n",
        "ax2.set_xticks(k_erro)\n",
        "ax2.grid(True, which='both', linestyle='--', alpha=0.7)\n",
        "ax2.legend(fontsize=11)\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.show()"
      ]
    }
  ]
}
