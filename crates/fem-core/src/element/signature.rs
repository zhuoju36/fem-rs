//! 单元**刚度签名**的确定性哈希工具。
//!
//! [`crate::element::Element::stiffness_signature`] 必须把**所有决定刚度矩阵的
//! 参数**（材料常数、截面、厚度、剪切开关、刚臂偏移、释放配置、单元类型等）
//! 混入同一个确定性 64 位签名；荷载状态（分布荷载 / 压力 / 温度 / 初应变 /
//! 密度）不进入刚度签名，它们由逐工况荷载重算负责。
//!
//! 这里用自带 FNV-1a 风格的哈希（不依赖 `std` 的随机种子）以保证同一模型在
//! 同一进程内跨工况稳定可比。调用方按固定顺序喂入字段，字段之间的顺序即语义。

use crate::material::{Orthotropic2D, Orthotropic3D};

/// 确定性结构签名的增量哈希器。
#[derive(Clone, Copy)]
pub(crate) struct SigHasher {
    state: u64,
}

impl SigHasher {
    pub(crate) fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }

    pub(crate) fn u64(mut self, v: u64) -> Self {
        self.state ^= v;
        self.state = self.state.wrapping_mul(0x0000_0100_0000_01b3);
        self
    }

    pub(crate) fn usize(self, v: usize) -> Self {
        self.u64(v as u64)
    }

    pub(crate) fn bool(self, v: bool) -> Self {
        self.u64(u64::from(v))
    }

    pub(crate) fn f64(self, v: f64) -> Self {
        self.u64(v.to_bits())
    }

    pub(crate) fn opt_f64(self, v: Option<f64>) -> Self {
        match v {
            Some(x) => self.u64(1).f64(x),
            None => self.u64(0),
        }
    }

    pub(crate) fn opt_pair_f64(self, v: Option<(f64, f64)>) -> Self {
        match v {
            Some((a, b)) => self.u64(1).f64(a).f64(b),
            None => self.u64(0),
        }
    }

    pub(crate) fn opt_triple_f64(self, v: Option<(f64, f64, f64)>) -> Self {
        match v {
            Some((a, b, c)) => self.u64(1).f64(a).f64(b).f64(c),
            None => self.u64(0),
        }
    }

    pub(crate) fn array_f64<const N: usize>(mut self, v: &[f64; N]) -> Self {
        for &x in v {
            self = self.f64(x);
        }
        self
    }

    /// 字符串按长度 + 字节喂入，避免不同长度串的拼接歧义。
    pub(crate) fn str(mut self, s: &str) -> Self {
        self = self.usize(s.len());
        for b in s.bytes() {
            self = self.u64(u64::from(b));
        }
        self
    }

    pub(crate) fn finish(self) -> u64 {
        let mut x = self.state;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^ (x >> 33)
    }
}

/// 正交各向异性 2D 材料的**机械刚度**常数 + 主轴角（热膨胀系数是荷载相关，
/// 不进入刚度签名）。
pub(crate) fn ortho2d(h: SigHasher, ortho: Option<(Orthotropic2D, f64)>) -> SigHasher {
    match ortho {
        Some((o, angle)) => h
            .u64(1)
            .f64(o.e1)
            .f64(o.e2)
            .f64(o.nu12)
            .f64(o.g12)
            .opt_triple_f64(o.out_of_plane)
            .f64(angle),
        None => h.u64(0),
    }
}

/// 正交各向异性 3D 材料。
pub(crate) fn ortho3d(h: SigHasher, ortho: Option<Orthotropic3D>) -> SigHasher {
    match ortho {
        Some(o) => h
            .u64(1)
            .f64(o.e1)
            .f64(o.e2)
            .f64(o.e3)
            .f64(o.nu12)
            .f64(o.nu23)
            .f64(o.nu13)
            .f64(o.g12)
            .f64(o.g23)
            .f64(o.g13),
        None => h.u64(0),
    }
}

/// 可选材料主轴矩阵 `[[e1],[e2],[e3]]`。
pub(crate) fn opt_mat3(h: SigHasher, axes: Option<[[f64; 3]; 3]>) -> SigHasher {
    match axes {
        Some(a) => {
            let mut h = h.u64(1);
            for row in a {
                h = h.array_f64(&row);
            }
            h
        }
        None => h.u64(0),
    }
}
