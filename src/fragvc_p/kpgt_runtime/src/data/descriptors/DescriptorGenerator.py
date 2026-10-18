# Copyright (c) 2018, Novartis Institutes for BioMedical Research Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above
#       copyright notice, this list of conditions and the following
#       disclaimer in the documentation and/or other materials provided
#       with the distribution.
#     * Neither the name of Novartis Institutes for BioMedical Research Inc.
#       nor the names of its contributors may be used to endorse or promote
#       products derived from this software without specific prior written
#       permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Small descriptor interface used by the KPGT runtime.

The release only computes RDKit 2D descriptors for SMILES strings. The
original upstream module also contained pretraining, SDF, and pandas helper
APIs that are not part of this runtime path.
"""

from __future__ import annotations

import logging

from rdkit import Chem


class DescriptorGenerator:
    REGISTRY = {}
    NAME = None

    def __init__(self):
        if not self.NAME:
            raise ValueError("DescriptorGenerator requires NAME")
        self.REGISTRY[self.NAME.lower()] = self
        self.columns = []

    def molFromSmiles(self, smiles):
        return Chem.MolFromSmiles(smiles)

    def molFromMol(self, mol):
        return mol

    def GetColumns(self):
        if self.NAME:
            return [(self.NAME + "_calculated", bool)] + self.columns
        return self.columns

    def calculateMol(self, m, smiles, internalParsing=False):
        raise NotImplementedError

    def processMol(self, m, smiles, internalParsing=False):
        if not internalParsing:
            m = self.molFromMol(m)

        result = self.calculateMol(m, smiles, internalParsing)
        if result is None:
            return None

        result = list(result)
        columns = self.GetColumns()
        failed = False
        for index, value in enumerate(result):
            if value is None:
                failed = True
                result[index] = columns[index + 1][1]()
        result.insert(0, not failed)
        return result

    def processMols(self, mols, smiles, internalParsing=False):
        if len(mols) != len(smiles):
            raise ValueError("Number of molecules does not match number of SMILES")
        return [
            self.processMol(mol, smile, internalParsing)
            for mol, smile in zip(mols, smiles)
        ]

    def process(self, smiles):
        try:
            mol = self.molFromSmiles(smiles)
        except Exception:
            logging.exception("Could not parse SMILES")
            return None
        if mol is None:
            return None
        return self.processMol(mol, smiles, internalParsing=True)

    def processSmiles(self, smiles, keep_mols=True):
        mols = []
        results = []
        for smile in smiles:
            mol = self.molFromSmiles(smile)
            mols.append(mol if keep_mols else None)
            results.append(self.processMol(mol, smile, internalParsing=True) if mol else None)
        return mols, results
